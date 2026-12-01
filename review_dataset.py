import csv
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import pygame

# ==========================================
# CONFIGURATION
# ==========================================
DATASET_DIR = Path("datasets")
IMAGES_DIR = DATASET_DIR / "images"
LABELS_CSV = DATASET_DIR / "labels.csv"
CONFIG_JSON = DATASET_DIR / "config_review.json"

WINDOW_WIDTH = 740
WINDOW_HEIGHT = 550
FPS = 60

# Colors
BG_COLOR = (28, 30, 36)
CARD_BG = (42, 45, 54)
INPUT_BG = (22, 24, 30)
TEXT_PRIMARY = (240, 242, 245)
TEXT_MUTED = (165, 172, 185)
ACCENT_BLUE = (65, 130, 230)
BTN_KEEP_COLOR = (34, 160, 88)
BTN_KEEP_HOVER = (42, 190, 105)
BTN_REMOVE_COLOR = (210, 58, 65)
BTN_REMOVE_HOVER = (235, 72, 80)
BTN_UNDO_COLOR = (85, 92, 110)
BTN_UNDO_HOVER = (105, 114, 135)
BTN_GOTO_COLOR = (58, 115, 195)
BTN_GOTO_HOVER = (74, 138, 228)
BTN_RESET_COLOR = (130, 95, 45)
BTN_RESET_HOVER = (160, 118, 55)


def load_pygame_image(img_path: Path, display_size: int = 250) -> pygame.Surface | None:
    """Loads an image via NumPy/OpenCV (Unicode-safe) and scales it cleanly for Pygame."""
    try:
        data = np.fromfile(str(img_path), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            return None
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (display_size, display_size), interpolation=cv2.INTER_NEAREST)
        surface = pygame.surfarray.make_surface(np.transpose(img_resized, (1, 0, 2)))
        return surface
    except Exception:
        return None


def find_khmer_font(size: int) -> pygame.font.Font:
    """Finds a system font capable of rendering Khmer script on Windows."""
    khmer_candidates = ["Leelawadee UI", "Khmer OS System", "Khmer UI", "Nirmala UI", "Arial"]
    for font_name in khmer_candidates:
        matched = pygame.font.match_font(font_name)
        if matched:
            return pygame.font.Font(matched, size)
    return pygame.font.SysFont(None, size)


class Button:
    def __init__(self, rect: tuple[int, int, int, int], text: str, color: tuple[int, int, int], hover_color: tuple[int, int, int]):
        self.rect = pygame.Rect(rect)
        self.text = text
        self.color = color
        self.hover_color = hover_color

    def draw(self, surface: pygame.Surface, font: pygame.font.Font, mouse_pos: tuple[int, int]) -> None:
        is_hover = self.rect.collidepoint(mouse_pos)
        current_color = self.hover_color if is_hover else self.color
        pygame.draw.rect(surface, current_color, self.rect, border_radius=10)
        pygame.draw.rect(surface, (255, 255, 255), self.rect, width=1, border_radius=10)

        label_surf = font.render(self.text, True, (255, 255, 255))
        label_rect = label_surf.get_rect(center=self.rect.center)
        surface.blit(label_surf, label_rect)

    def is_clicked(self, pos: tuple[int, int]) -> bool:
        return self.rect.collidepoint(pos)


def load_records() -> list[tuple[str, str]]:
    if not LABELS_CSV.exists():
        print(f"Could not find '{LABELS_CSV}'. Run cleanup_raw_image.py first.")
        return []
    records = []
    with open(LABELS_CSV, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fname = row.get("filename", "").strip()
            label = row.get("text", "").strip()
            if fname and (IMAGES_DIR / fname).exists():
                records.append((fname, label))
    return records


def load_review_config() -> dict:
    """Loads saved review progress and last_index from config_review.json."""
    if CONFIG_JSON.exists():
        try:
            with open(CONFIG_JSON, mode="r", encoding="utf-8") as f:
                data = json.load(f)
                return {
                    "last_index": int(data.get("last_index", 0)),
                    "kept": list(data.get("kept", [])),
                    "removed": list(data.get("removed", [])),
                }
        except Exception as e:
            print(f"[Warning] Could not read '{CONFIG_JSON}', starting fresh: {e}")
    return {"last_index": 0, "kept": [], "removed": []}


def save_review_config(last_index: int, kept_list: list[str], removed_list: list[str]) -> None:
    """Writes current position and kept/removed file lists to config_review.json."""
    CONFIG_JSON.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "last_index": last_index,
        "kept_count": len(kept_list),
        "removed_count": len(removed_list),
        "kept": kept_list,
        "removed": removed_list,
    }
    with open(CONFIG_JSON, mode="w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def apply_dataset_changes(
    all_records: list[tuple[str, str]],
    last_index: int,
    kept_set: set[str],
    removed_set: set[str],
) -> None:
    """
    Deletes files marked in removed_set, preserves all non-removed files in labels.csv,
    and saves last_index + decisions to config_review.json.
    """
    deleted_count = 0
    for fname in removed_set:
        target = IMAGES_DIR / fname
        if target.exists():
            try:
                target.unlink()
                deleted_count += 1
            except Exception as e:
                print(f"[Error] Could not delete {target}: {e}")

    final_records = [(fname, lbl) for fname, lbl in all_records if fname not in removed_set]

    with open(LABELS_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "text"])
        writer.writerows(final_records)

    save_review_config(last_index, sorted(kept_set), sorted(removed_set))
    print(f"\nProgress saved to '{CONFIG_JSON}' (stopped at index {last_index + 1}).")
    print(f"Total Reviewed -> Kept: {len(kept_set)} | Removed: {len(removed_set)} (Deleted {deleted_count} files).")
    print(f"Remaining in '{LABELS_CSV}': {len(final_records)} images.")


def parse_cli_index() -> int | None:
    """Parses `--index <N>` (1-based) or `--index=<N>` from command-line arguments."""
    for i, arg in enumerate(sys.argv):
        if arg == "--index" and i + 1 < len(sys.argv):
            try:
                return max(0, int(sys.argv[i + 1]) - 1)
            except ValueError:
                print(f"[Warning] Invalid --index value '{sys.argv[i + 1]}', ignoring.")
        elif arg.startswith("--index="):
            try:
                return max(0, int(arg.split("=", 1)[1]) - 1)
            except ValueError:
                print(f"[Warning] Invalid --index value '{arg}', ignoring.")
    return None


def main() -> None:
    if "--reset" in sys.argv and CONFIG_JSON.exists():
        CONFIG_JSON.unlink()
        print(f"Reset '{CONFIG_JSON}'. Starting review from index 1.")

    all_records = load_records()
    if not all_records:
        print("No valid images found to review.")
        return

    total_records = len(all_records)
    config = load_review_config()
    kept_set: set[str] = set(config["kept"])
    removed_set: set[str] = set(config["removed"])
    already_reviewed = kept_set | removed_set

    cli_idx = parse_cli_index()

    if cli_idx is not None:
        index = min(cli_idx, total_records - 1)
        print(f"Jumping directly to image #{index + 1} (of {total_records}) via --index.")
    else:
        # Resume from saved last_index if valid, otherwise find first unreviewed image
        saved_idx = config.get("last_index", 0)
        if 0 <= saved_idx < total_records and all_records[saved_idx][0] not in already_reviewed:
            index = saved_idx
        else:
            unreviewed_indices = [i for i, (fname, _) in enumerate(all_records) if fname not in already_reviewed]
            index = unreviewed_indices[0] if unreviewed_indices else 0

    print(f"Loaded '{CONFIG_JSON}': {len(kept_set)} kept, {len(removed_set)} removed. Starting at #{index + 1}.")

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("KScript Dataset Reviewer — Keep, Remove, or Jump to Index")
    clock = pygame.time.Clock()

    font_title = pygame.font.SysFont("Segoe UI", 19, bold=True)
    font_sub = pygame.font.SysFont("Segoe UI", 15)
    font_khmer = find_khmer_font(48)
    font_btn = pygame.font.SysFont("Segoe UI", 19, bold=True)

    # Top Utility Buttons
    btn_goto = Button((WINDOW_WIDTH - 340, 16, 100, 34), "Go To [G]", BTN_GOTO_COLOR, BTN_GOTO_HOVER)
    btn_undo = Button((WINDOW_WIDTH - 230, 16, 95, 34), "Undo [Z]", BTN_UNDO_COLOR, BTN_UNDO_HOVER)
    btn_reset = Button((WINDOW_WIDTH - 125, 16, 100, 34), "Reset [F5]", BTN_RESET_COLOR, BTN_RESET_HOVER)

    # Main Action Buttons
    btn_remove = Button((120, 415, 220, 56), "REMOVE  [Del / X]", BTN_REMOVE_COLOR, BTN_REMOVE_HOVER)
    btn_keep = Button((400, 415, 220, 56), "SAVE / KEEP  [Space]", BTN_KEEP_COLOR, BTN_KEEP_HOVER)

    session_history: list[tuple[int, str, str, str]] = []
    cached_surface: pygame.Surface | None = None
    cached_fname = ""

    # Go-To index input modal state
    goto_mode = False
    goto_text = ""

    def jump_to_index(target_1based: int) -> None:
        nonlocal index, cached_fname
        clamped = max(1, min(total_records, target_1based)) - 1
        index = clamped
        cached_fname = ""
        save_review_config(index, sorted(kept_set), sorted(removed_set))

    def record_decision(fname: str, label: str, action: str) -> None:
        nonlocal index
        session_history.append((index, fname, label, action))
        if action == "keep":
            kept_set.add(fname)
            removed_set.discard(fname)
        else:
            removed_set.add(fname)
            kept_set.discard(fname)
        index += 1
        save_review_config(index, sorted(kept_set), sorted(removed_set))

    def undo_last() -> None:
        nonlocal index, cached_fname
        if session_history:
            prev_idx, prev_fname, _, _ = session_history.pop()
            kept_set.discard(prev_fname)
            removed_set.discard(prev_fname)
            index = prev_idx
            cached_fname = ""
            save_review_config(index, sorted(kept_set), sorted(removed_set))

    def reset_from_start() -> None:
        nonlocal index, cached_fname
        kept_set.clear()
        removed_set.clear()
        session_history.clear()
        index = 0
        cached_fname = ""
        save_review_config(0, [], [])
        print("Reset progress! Restarting at image #1.")

    running = True
    while running:
        mouse_pos = pygame.mouse.get_pos()

        if index >= total_records:
            apply_dataset_changes(all_records, total_records, kept_set, removed_set)
            break

        curr_fname, curr_label = all_records[index]
        if cached_fname != curr_fname:
            cached_surface = load_pygame_image(IMAGES_DIR / curr_fname, display_size=250)
            cached_fname = curr_fname

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                apply_dataset_changes(all_records, index, kept_set, removed_set)
                running = False

            # Handle typing inside Go-To index prompt
            elif goto_mode:
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_RETURN:
                        if goto_text.isdigit():
                            jump_to_index(int(goto_text))
                        goto_mode = False
                        goto_text = ""
                    elif event.key == pygame.K_ESCAPE:
                        goto_mode = False
                        goto_text = ""
                    elif event.key == pygame.K_BACKSPACE:
                        goto_text = goto_text[:-1]
                    elif event.unicode.isdigit() and len(goto_text) < 7:
                        goto_text += event.unicode
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    goto_mode = False
                    goto_text = ""

            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if btn_keep.is_clicked(event.pos):
                    record_decision(curr_fname, curr_label, "keep")
                elif btn_remove.is_clicked(event.pos):
                    record_decision(curr_fname, curr_label, "remove")
                elif btn_undo.is_clicked(event.pos):
                    undo_last()
                elif btn_goto.is_clicked(event.pos):
                    goto_mode = True
                    goto_text = ""
                elif btn_reset.is_clicked(event.pos):
                    reset_from_start()

            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_SPACE, pygame.K_RETURN, pygame.K_RIGHT, pygame.K_s):
                    record_decision(curr_fname, curr_label, "keep")
                elif event.key in (pygame.K_DELETE, pygame.K_BACKSPACE, pygame.K_x, pygame.K_LEFT, pygame.K_r):
                    record_decision(curr_fname, curr_label, "remove")
                elif event.key == pygame.K_g:
                    goto_mode = True
                    goto_text = ""
                elif event.key == pygame.K_z:
                    undo_last()
                elif event.key == pygame.K_F5:
                    reset_from_start()
                elif event.key == pygame.K_ESCAPE:
                    apply_dataset_changes(all_records, index, kept_set, removed_set)
                    running = False

        if not running:
            break

        # ==========================================
        # RENDER UI
        # ==========================================
        screen.fill(BG_COLOR)

        # Top Status Header
        progress_text = f"Index: {index + 1} / {total_records}  |  Kept: {len(kept_set)}  |  Removed: {len(removed_set)}"
        prog_surf = font_title.render(progress_text, True, TEXT_PRIMARY)
        screen.blit(prog_surf, (24, 21))

        # Progress Bar
        bar_rect = pygame.Rect(24, 60, WINDOW_WIDTH - 48, 8)
        pygame.draw.rect(screen, CARD_BG, bar_rect, border_radius=4)
        fill_w = int(((index + 1) / max(1, total_records)) * bar_rect.width)
        if fill_w > 0:
            pygame.draw.rect(screen, BTN_KEEP_COLOR, (24, 60, fill_w, 8), border_radius=4)

        # Center Card
        card_rect = pygame.Rect(120, 88, 500, 302)
        pygame.draw.rect(screen, CARD_BG, card_rect, border_radius=14)

        if cached_surface is not None:
            img_rect = cached_surface.get_rect(topleft=(145, 113))
            pygame.draw.rect(screen, (90, 95, 110), img_rect.inflate(4, 4), width=2)
            screen.blit(cached_surface, img_rect)

        # Label & Status Info
        lbl_header = font_sub.render("Label (Character):", True, TEXT_MUTED)
        screen.blit(lbl_header, (425, 125))

        khmer_surf = font_khmer.render(curr_label, True, TEXT_PRIMARY)
        screen.blit(khmer_surf, (455, 160))

        file_surf = font_sub.render(curr_fname, True, TEXT_MUTED)
        screen.blit(file_surf, (425, 245))

        # Show if current index already has a recorded status
        if curr_fname in kept_set:
            status_text, status_color = "Status: KEPT", BTN_KEEP_COLOR
        elif curr_fname in removed_set:
            status_text, status_color = "Status: REMOVED", BTN_REMOVE_COLOR
        else:
            status_text, status_color = "Status: Unreviewed", TEXT_MUTED

        status_surf = font_sub.render(status_text, True, status_color)
        screen.blit(status_surf, (425, 275))

        # Top & Bottom Buttons
        btn_goto.draw(screen, font_sub, mouse_pos)
        if session_history:
            btn_undo.draw(screen, font_sub, mouse_pos)
        btn_reset.draw(screen, font_sub, mouse_pos)

        btn_remove.draw(screen, font_btn, mouse_pos)
        btn_keep.draw(screen, font_btn, mouse_pos)

        # Footer Hint
        hint_surf = font_sub.render("Press [G] or '--index N' to jump to any index. Press [ESC] to save & exit.", True, TEXT_MUTED)
        hint_rect = hint_surf.get_rect(center=(WINDOW_WIDTH // 2, WINDOW_HEIGHT - 24))
        screen.blit(hint_surf, hint_rect)

        # Go-To Index Input Overlay
        if goto_mode:
            overlay = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 175))
            screen.blit(overlay, (0, 0))

            modal_rect = pygame.Rect((WINDOW_WIDTH - 360) // 2, (WINDOW_HEIGHT - 160) // 2, 360, 160)
            pygame.draw.rect(screen, CARD_BG, modal_rect, border_radius=12)
            pygame.draw.rect(screen, ACCENT_BLUE, modal_rect, width=2, border_radius=12)

            prompt_surf = font_title.render(f"Jump to Index (1 - {total_records}):", True, TEXT_PRIMARY)
            screen.blit(prompt_surf, (modal_rect.x + 24, modal_rect.y + 20))

            box_rect = pygame.Rect(modal_rect.x + 24, modal_rect.y + 62, 312, 42)
            pygame.draw.rect(screen, INPUT_BG, box_rect, border_radius=8)
            pygame.draw.rect(screen, ACCENT_BLUE, box_rect, width=2, border_radius=8)

            typed_surf = font_title.render(goto_text + "|", True, TEXT_PRIMARY)
            screen.blit(typed_surf, (box_rect.x + 12, box_rect.y + 8))

            sub_surf = font_sub.render("Enter = Jump   |   Esc = Cancel", True, TEXT_MUTED)
            screen.blit(sub_surf, (modal_rect.x + 24, modal_rect.y + 118))

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()