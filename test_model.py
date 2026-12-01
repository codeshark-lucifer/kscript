from pathlib import Path
import cv2
import numpy as np
import pygame
import torch
import torch.nn as nn

# ==========================================
# CONFIGURATION
# ==========================================
CHECKPOINT_PATH = Path("checkpoints/khmer_crnn_best.pt")
CANVAS_SIZE = 320                          # Drawing pad size in pixels
PANEL_WIDTH = 340                          # Right-side prediction & preview panel
WINDOW_WIDTH = CANVAS_SIZE + PANEL_WIDTH + 60
WINDOW_HEIGHT = CANVAS_SIZE + 110
BRUSH_RADIUS = 12                          # Stroke thickness on the 320x320 canvas

TARGET_SIZE = 64                           # Must match training image size
PREDICTION_PAUSE_MS = 300                  # Predict after the brush pauses
# ==========================================
# 1. MODEL ARCHITECTURE
# ==========================================
class KhmerCRNN(nn.Module):
    def __init__(self, num_classes: int, hidden_size: int = 128):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, None)),
        )
        self.rnn = nn.LSTM(
            input_size=256,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            dropout=0.2,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.cnn(x)
        features = features.squeeze(2).permute(0, 2, 1)
        seq_out, _ = self.rnn(features)
        logits = self.fc(seq_out).log_softmax(2)
        return logits.permute(1, 0, 2)


# ==========================================
# 2. CTC DECODING & PREPROCESSING
# ==========================================
def ctc_greedy_decode(log_probs: torch.Tensor, idx_to_char: dict[int, str], blank_idx: int = 0) -> str:
    """Decodes (T, 1, C) log_probs using greedy CTC collapsing."""
    preds = log_probs.argmax(dim=2)[:, 0].tolist()
    chars: list[str] = []
    prev = None
    for p in preds:
        if p != blank_idx and p != prev:
            chars.append(idx_to_char.get(p, ""))
        prev = p
    return "".join(chars)


def preprocess_canvas(surface: pygame.Surface) -> np.ndarray:
    """
    Resizes the white-on-black drawing to the same 64x64 grayscale format
    used by the training dataset.
    """
    arr = pygame.surfarray.array3d(surface).transpose(1, 0, 2)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    _, stroke = cv2.threshold(gray, 40, 255, cv2.THRESH_BINARY)
    return cv2.resize(
        stroke,
        (TARGET_SIZE, TARGET_SIZE),
        interpolation=cv2.INTER_AREA,
    )


def load_khmer_font(size: int) -> pygame.font.Font:
    """Finds a Windows/Linux font capable of rendering Khmer script."""
    candidates = [
        "Khmer OS Siemreap",
        "Khmer OS System",
        "Khmer OS",
        "Leelawadee UI",
        "DaunPenh",
        "Noto Sans Khmer",
    ]
    for name in candidates:
        matched = pygame.font.match_font(name)
        if matched:
            return pygame.font.Font(matched, size)
    return pygame.font.SysFont("sans", size)


# ==========================================
# 3. MAIN PYGAME APP
# ==========================================
def main() -> None:
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {CHECKPOINT_PATH.resolve()}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)

    vocab = checkpoint["vocab"]
    num_classes = checkpoint["num_classes"]

    # Training stores vocab as a list and reserves index 0 for CTC blank.
    if isinstance(vocab, dict):
        first_key = next(iter(vocab.keys()))
        if isinstance(first_key, str):
            idx_to_char = {idx: ch for ch, idx in vocab.items()}
        else:
            idx_to_char = {int(idx): ch for idx, ch in vocab.items()}
    else:
        idx_to_char = {i + 1: ch for i, ch in enumerate(vocab)}

    model = KhmerCRNN(num_classes=num_classes).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Khmer Handwritten Character Tester")
    clock = pygame.time.Clock()

    ui_font = pygame.font.SysFont("segoeui", 18)
    small_font = pygame.font.SysFont("segoeui", 14)
    khmer_font = load_khmer_font(84)

    # Drawing surface (black background, white strokes)
    canvas_surf = pygame.Surface((CANVAS_SIZE, CANVAS_SIZE))
    canvas_surf.fill((0, 0, 0))
    canvas_rect = pygame.Rect(20, 65, CANVAS_SIZE, CANVAS_SIZE)

    drawing = False
    brush_radius = BRUSH_RADIUS
    prediction_pending = False
    last_brush_motion = 0
    last_pos: tuple[int, int] | None = None
    pred_text = "-"
    confidence = 0.0
    processed_64 = np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=np.uint8)

    def run_prediction() -> None:
        nonlocal pred_text, confidence, processed_64
        processed_64 = preprocess_canvas(canvas_surf)
        if np.count_nonzero(processed_64) == 0:
            pred_text = "-"
            confidence = 0.0
            return

        tensor_img = (
            (torch.tensor(processed_64, dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 127.5) - 1.0
        ).to(device)

        with torch.no_grad():
            log_probs = model(tensor_img)
            probs = log_probs.exp().max(dim=2).values
            pred_text = ctc_greedy_decode(log_probs, idx_to_char, blank_idx=0) or "?"
            confidence = float(probs.mean().item())

    def draw_smooth_line(surf: pygame.Surface, start: tuple[int, int], end: tuple[int, int]) -> None:
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        steps = max(abs(dx), abs(dy), 1)
        for i in range(steps + 1):
            x = int(start[0] + dx * i / steps)
            y = int(start[1] + dy * i / steps)
            pygame.draw.circle(surf, (255, 255, 255), (x, y), brush_radius)

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key in (pygame.K_c, pygame.K_SPACE):
                    canvas_surf.fill((0, 0, 0))
                    pred_text = "-"
                    confidence = 0.0
                    processed_64 = np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=np.uint8)
                    prediction_pending = False
                elif event.key == pygame.K_LEFTBRACKET:
                    brush_radius = max(4, brush_radius - 2)
                elif event.key == pygame.K_RIGHTBRACKET:
                    brush_radius = min(28, brush_radius + 2)

            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if canvas_rect.collidepoint(event.pos):
                    drawing = True
                    local_pos = (event.pos[0] - canvas_rect.x, event.pos[1] - canvas_rect.y)
                    pygame.draw.circle(canvas_surf, (255, 255, 255), local_pos, brush_radius)
                    last_pos = local_pos
                    run_prediction()
                    prediction_pending = False

            elif event.type == pygame.MOUSEMOTION and drawing:
                local_pos = (event.pos[0] - canvas_rect.x, event.pos[1] - canvas_rect.y)
                if last_pos is not None:
                    draw_smooth_line(canvas_surf, last_pos, local_pos)
                last_pos = local_pos
                last_brush_motion = pygame.time.get_ticks()
                prediction_pending = True

            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                if drawing:
                    drawing = False
                    last_pos = None
                    run_prediction()
                    prediction_pending = False

        if (
            drawing
            and prediction_pending
            and pygame.time.get_ticks() - last_brush_motion >= PREDICTION_PAUSE_MS
        ):
            run_prediction()
            prediction_pending = False

        # --- Render UI ---
        screen.fill((28, 30, 36))

        header = ui_font.render("Draw a Khmer Character (Left-Click: Draw | C / Space: Clear | [ / ]: Brush)", True, (220, 225, 235))
        screen.blit(header, (20, 22))

        # Left: Drawing Canvas
        pygame.draw.rect(screen, (90, 95, 110), canvas_rect.inflate(4, 4), width=2)
        screen.blit(canvas_surf, canvas_rect.topleft)

        # Right: Prediction Box
        panel_x = canvas_rect.right + 25
        panel_rect = pygame.Rect(panel_x, 65, PANEL_WIDTH, CANVAS_SIZE)
        pygame.draw.rect(screen, (38, 41, 49), panel_rect, border_radius=8)
        pygame.draw.rect(screen, (75, 80, 95), panel_rect, width=1, border_radius=8)

        lbl_pred = ui_font.render("Model Prediction:", True, (170, 178, 195))
        screen.blit(lbl_pred, (panel_x + 20, 82))

        char_surf = khmer_font.render(pred_text, True, (80, 230, 140))
        char_rect = char_surf.get_rect(center=(panel_x + PANEL_WIDTH // 2, 175))
        screen.blit(char_surf, char_rect)

        conf_color = (80, 230, 140) if confidence >= 0.80 else (245, 195, 65)
        conf_surf = ui_font.render(f"Confidence: {confidence:.1%}", True, conf_color)
        conf_rect = conf_surf.get_rect(center=(panel_x + PANEL_WIDTH // 2, 240))
        screen.blit(conf_surf, conf_rect)

        # Show the exact 64x64 normalized image fed into the model
        lbl_norm = small_font.render("64x64 Model Input:", True, (150, 158, 175))
        screen.blit(lbl_norm, (panel_x + 20, 275))

        preview_rgb = np.stack([processed_64] * 3, axis=-1).transpose(1, 0, 2)
        preview_surf = pygame.surfarray.make_surface(preview_rgb)
        preview_scaled = pygame.transform.scale(preview_surf, (84, 84))
        preview_rect = pygame.Rect(panel_x + 20, 298, 84, 84)
        screen.blit(preview_scaled, preview_rect.topleft)
        pygame.draw.rect(screen, (110, 115, 130), preview_rect, width=1)

        brush_info = small_font.render(f"Brush radius: {brush_radius}px", True, (150, 158, 175))
        screen.blit(brush_info, (panel_x + 125, 330))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()