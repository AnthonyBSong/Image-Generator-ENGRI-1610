import argparse
from dataclasses import dataclass
from PIL import Image
import numpy as np
from pathlib import Path

@dataclass
class ImageGenResult:
    image: np.ndarray
    initial_error: float
    final_error: float
    iterations: int
    accepted: int
    history: list[float]
    process_images: list[np.ndarray]


def upload_image(file_path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    print(f"Uploading image from {file_path}")
    if not file_path.exists():
        raise FileNotFoundError(f"File {file_path} does not exist.")

    image: Image.Image = Image.open(file_path).convert("RGB")
    if size is not None:
        image = image.resize(size, Image.Resampling.LANCZOS)

    arr: np.ndarray = np.array(image)
    arr = arr.astype(np.float32) / 255.0
    return arr


def save_image(arr: np.ndarray, file_path: Path) -> None:
    print(f"Saving image to {file_path}")
    file_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(arr, 0.0, 1.0)
    arr = (arr * 255).astype(np.uint8)
    image: Image.Image = Image.fromarray(arr)
    image.save(file_path)


def array_to_image(arr: np.ndarray) -> Image.Image:
    arr = np.clip(arr, 0.0, 1.0)
    return Image.fromarray((arr * 255).astype(np.uint8))


def resize_image_array(arr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    image = array_to_image(arr)
    image = image.resize(size, Image.Resampling.LANCZOS)
    resized = np.array(image).astype(np.float32) / 255.0
    return resized


def resize_to_same_dimensions(
    arr1: np.ndarray,
    arr2: np.ndarray,
    size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if arr1.ndim != 3 or arr1.shape[2] != 3:
        raise ValueError("arr1 must be an RGB array with shape (height, width, 3).")
    if arr2.ndim != 3 or arr2.shape[2] != 3:
        raise ValueError("arr2 must be an RGB array with shape (height, width, 3).")

    if size is None:
        width = min(arr1.shape[1], arr2.shape[1])
        height = min(arr1.shape[0], arr2.shape[0])
        size = (width, height)

    if size[0] < 1 or size[1] < 1:
        raise ValueError("Resize dimensions must be positive.")

    if (arr1.shape[1], arr1.shape[0]) != size:
        arr1 = resize_image_array(arr1, size)
    if (arr2.shape[1], arr2.shape[0]) != size:
        arr2 = resize_image_array(arr2, size)
    return arr1, arr2


def _square_tile(arr: np.ndarray, tile_size: int) -> Image.Image:
    image = array_to_image(arr)
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    image = image.crop((left, top, left + side, top + side))
    return image.resize((tile_size, tile_size), Image.Resampling.LANCZOS)


def save_process_grid(
    start_image: np.ndarray,
    process_images: list[np.ndarray],
    final_image: np.ndarray,
    target_image: np.ndarray,
    file_path: Path,
    *,
    tile_size: int = 600,
    gutter: int = 18,
) -> None:
    print(f"Saving process grid to {file_path}")
    file_path.parent.mkdir(parents=True, exist_ok=True)

    if len(process_images) != 6:
        raise ValueError("process_images must contain exactly 6 images.")

    tiles = [start_image] + process_images + [final_image, target_image]
    grid_size = 3 * tile_size + 4 * gutter
    grid = Image.new("RGB", (grid_size, grid_size), (248, 248, 246))

    for index, arr in enumerate(tiles):
        row, col = divmod(index, 3)
        x = gutter + col * (tile_size + gutter)
        y = gutter + row * (tile_size + gutter)
        grid.paste(_square_tile(arr, tile_size), (x, y))

    grid.save(file_path)


def euclidean_distance(arr1: np.ndarray, arr2: np.ndarray) -> float:
    return float(np.sqrt(np.sum((arr1 - arr2) ** 2)))


def _circle_mask(
    height: int,
    width: int,
    center_x: int,
    center_y: int,
    radius: int,
) -> np.ndarray:
    y_grid, x_grid = np.ogrid[:height, :width]
    return (x_grid - center_x) ** 2 + (y_grid - center_y) ** 2 <= radius ** 2


def _random_circle_candidate(
    image: np.ndarray,
    rng: np.random.Generator,
    min_radius: int,
    max_radius: int,
    alpha: float,
) -> np.ndarray:
    height, width, _ = image.shape
    center_x = int(rng.integers(0, width))
    center_y = int(rng.integers(0, height))
    radius = int(rng.integers(min_radius, max_radius + 1))
    color = rng.random(3, dtype=np.float32)

    candidate = image.copy()
    mask = _circle_mask(height, width, center_x, center_y, radius)
    candidate[mask] = (1.0 - alpha) * candidate[mask] + alpha * color
    return candidate


def _best_circle_candidate(
    image: np.ndarray,
    target: np.ndarray,
    current_error: float,
    rng: np.random.Generator,
    min_radius: int,
    max_radius: int,
    alpha: float,
    circles_per_iteration: int,
) -> tuple[np.ndarray, float, bool]:
    best_image = image
    best_error = current_error

    for _ in range(circles_per_iteration):
        candidate = _random_circle_candidate(
            image,
            rng,
            min_radius=min_radius,
            max_radius=max_radius,
            alpha=alpha,
        )
        candidate_error = euclidean_distance(candidate, target)
        if candidate_error < best_error:
            best_image = candidate
            best_error = candidate_error

    return best_image, best_error, best_error < current_error


def _validate_generation_params(
    start_image: np.ndarray,
    target_image: np.ndarray,
    max_iter: int,
    min_radius: int,
    max_radius: int | None,
    alpha: float,
    circles_per_iteration: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    start_image, target_image = resize_to_same_dimensions(start_image, target_image)
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1.")
    if min_radius < 1:
        raise ValueError("min_radius must be at least 1.")
    if circles_per_iteration < 1:
        raise ValueError("circles_per_iteration must be at least 1.")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in the range (0, 1].")

    height, width, _ = start_image.shape
    if max_radius is None:
        max_radius = max(1, min(height, width) // 8)
    if max_radius < min_radius:
        raise ValueError("max_radius must be greater than or equal to min_radius.")
    return start_image, target_image, max_radius


def image_gen(
    start_image: np.ndarray,
    target_image: np.ndarray,
    *,
    converge: bool = False,
    max_error: float = 5.0,
    max_iter: int = 10_000,
    min_radius: int = 1,
    max_radius: int | None = None,
    alpha: float = 1.0,
    circles_per_iteration: int = 1,
    seed: int | None = None,
    save_every: int | None = None,
    output_dir: Path | None = None,
) -> ImageGenResult:
    start_image, target_image, max_radius = _validate_generation_params(
        start_image,
        target_image,
        max_iter=max_iter,
        min_radius=min_radius,
        max_radius=max_radius,
        alpha=alpha,
        circles_per_iteration=circles_per_iteration,
    )

    rng = np.random.default_rng(seed)
    current = np.clip(start_image.copy(), 0.0, 1.0)
    target = np.clip(target_image, 0.0, 1.0)
    current_error = euclidean_distance(current, target)
    initial_error = current_error
    accepted = 0
    history = [current_error]
    snapshot_iterations = [max(1, round(max_iter * step / 7)) for step in range(1, 7)]
    process_images: list[np.ndarray] = []
    next_snapshot = 0

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    for iteration in range(1, max_iter + 1):
        candidate, candidate_error, improved = _best_circle_candidate(
            current,
            target,
            current_error,
            rng,
            min_radius=min_radius,
            max_radius=max_radius,
            alpha=alpha,
            circles_per_iteration=circles_per_iteration,
        )

        if improved:
            current = candidate
            current_error = candidate_error
            accepted += 1

        history.append(current_error)

        while (
            next_snapshot < len(snapshot_iterations)
            and iteration >= snapshot_iterations[next_snapshot]
        ):
            process_images.append(current.copy())
            next_snapshot += 1

        if save_every is not None and output_dir is not None and iteration % save_every == 0:
            save_image(current, output_dir / f"iteration_{iteration:06d}.png")

        if converge and current_error <= max_error:
            break

    while len(process_images) < 6:
        process_images.append(current.copy())

    return ImageGenResult(
        image=current,
        initial_error=initial_error,
        final_error=current_error,
        iterations=iteration,
        accepted=accepted,
        history=history,
        process_images=process_images,
    )


def show_realtime_generation(
    start_image: np.ndarray,
    target_image: np.ndarray,
    *,
    converge: bool = False,
    max_error: float = 5.0,
    max_iter: int = 10_000,
    min_radius: int = 1,
    max_radius: int | None = None,
    alpha: float = 1.0,
    circles_per_iteration: int = 1,
    seed: int | None = None,
    attempts_per_frame: int = 25,
    display_width: int = 360,
    output_path: Path | None = None,
    process_output_path: Path | None = None,
) -> None:
    import tkinter as tk
    from tkinter import ttk
    from PIL import ImageTk

    start_image, target_image, max_radius = _validate_generation_params(
        start_image,
        target_image,
        max_iter=max_iter,
        min_radius=min_radius,
        max_radius=max_radius,
        alpha=alpha,
        circles_per_iteration=circles_per_iteration,
    )
    if attempts_per_frame < 1:
        raise ValueError("attempts_per_frame must be at least 1.")

    rng = np.random.default_rng(seed)
    current = np.clip(start_image.copy(), 0.0, 1.0)
    target = np.clip(target_image, 0.0, 1.0)
    current_error = euclidean_distance(current, target)
    iteration = 0
    accepted = 0
    running = False
    saved = False
    snapshot_iterations = [max(1, round(max_iter * step / 7)) for step in range(1, 7)]
    process_images: list[np.ndarray] = []
    next_snapshot = 0

    def display_image(arr: np.ndarray) -> ImageTk.PhotoImage:
        image = array_to_image(arr)
        width, height = image.size
        scale = min(1.0, display_width / width)
        display_size = (max(1, int(width * scale)), max(1, int(height * scale)))
        if display_size != image.size:
            image = image.resize(display_size, Image.Resampling.LANCZOS)
        return ImageTk.PhotoImage(image)

    root = tk.Tk()
    root.title("MIST Image Generator")

    stats_var = tk.StringVar()
    status_var = tk.StringVar(value="Ready")

    controls = ttk.Frame(root, padding=10)
    controls.grid(row=0, column=0, columnspan=3, sticky="ew")
    controls.columnconfigure(0, weight=1)

    stats_label = ttk.Label(controls, textvariable=stats_var)
    stats_label.grid(row=0, column=0, sticky="w")

    button_frame = ttk.Frame(controls)
    button_frame.grid(row=0, column=1, sticky="e")

    image_frame = ttk.Frame(root, padding=(10, 0, 10, 10))
    image_frame.grid(row=1, column=0, columnspan=3)

    ttk.Label(image_frame, text="Initial Image").grid(row=0, column=0, pady=(0, 6))
    ttk.Label(image_frame, text="Generated Image").grid(row=0, column=1, pady=(0, 6))
    ttk.Label(image_frame, text="Final Image").grid(row=0, column=2, pady=(0, 6))

    initial_photo = display_image(start_image)
    current_photo = display_image(current)
    target_photo = display_image(target)
    initial_label = ttk.Label(image_frame, image=initial_photo)
    current_label = ttk.Label(image_frame, image=current_photo)
    target_label = ttk.Label(image_frame, image=target_photo)
    initial_label.grid(row=1, column=0, padx=(0, 10))
    current_label.grid(row=1, column=1, padx=10)
    target_label.grid(row=1, column=2, padx=(10, 0))
    initial_label.image = initial_photo
    current_label.image = current_photo
    target_label.image = target_photo

    footer = ttk.Label(root, textvariable=status_var, padding=(10, 0, 10, 10))
    footer.grid(row=2, column=0, columnspan=3, sticky="w")

    def update_stats() -> None:
        stats_var.set(
            f"Iterations: {iteration}/{max_iter}    "
            f"Accepted circles: {accepted}    "
            f"Euclidean distance: {current_error:.4f}"
        )

    def update_current_image() -> None:
        photo = display_image(current)
        current_label.configure(image=photo)
        current_label.image = photo

    def padded_process_images() -> list[np.ndarray]:
        images = [image.copy() for image in process_images]
        while len(images) < 6:
            images.append(current.copy())
        return images

    def save_outputs() -> None:
        nonlocal saved
        if saved:
            return
        saved = True
        if output_path is not None:
            save_image(current, output_path)
        if process_output_path is not None:
            save_process_grid(
                start_image,
                padded_process_images(),
                current,
                target,
                process_output_path,
            )

    def stop(reason: str) -> None:
        nonlocal running
        running = False
        run_button.configure(state="normal")
        status_var.set(reason)
        save_outputs()

    def run_batch() -> None:
        nonlocal current, current_error, iteration, accepted, next_snapshot
        if not running:
            return

        changed = False
        for _ in range(attempts_per_frame):
            if iteration >= max_iter:
                stop("Stopped at max_iter.")
                return
            if converge and current_error <= max_error:
                stop("Stopped at max_error convergence.")
                return

            iteration += 1
            candidate, candidate_error, improved = _best_circle_candidate(
                current,
                target,
                current_error,
                rng,
                min_radius=min_radius,
                max_radius=max_radius,
                alpha=alpha,
                circles_per_iteration=circles_per_iteration,
            )

            if improved:
                current = candidate
                current_error = candidate_error
                accepted += 1
                changed = True

            while (
                next_snapshot < len(snapshot_iterations)
                and iteration >= snapshot_iterations[next_snapshot]
            ):
                process_images.append(current.copy())
                next_snapshot += 1

        update_stats()
        if changed:
            update_current_image()
        root.after(1, run_batch)

    def start_running() -> None:
        nonlocal running
        if running:
            return
        running = True
        run_button.configure(state="disabled")
        status_var.set("Running")
        run_batch()

    def close_window() -> None:
        save_outputs()
        root.destroy()

    run_button = ttk.Button(button_frame, text="Run", command=start_running)
    run_button.grid(row=0, column=0, padx=(0, 6))
    ttk.Button(button_frame, text="Close", command=close_window).grid(row=0, column=1)
    root.protocol("WM_DELETE_WINDOW", close_window)

    update_stats()
    root.mainloop()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Approximate a target image by accepting random colored circles that reduce error."
    )
    parser.add_argument("target", type=Path, help="Target/reference image path.")
    parser.add_argument("output", type=Path, help="Generated output image path.")
    parser.add_argument(
        "--start",
        type=Path,
        help="Optional starting image. If omitted, starts from a white canvas.",
    )
    parser.add_argument("--width", type=int, help="Resize target/start image to this width.")
    parser.add_argument("--height", type=int, help="Resize target/start image to this height.")
    parser.add_argument("--converge", action="store_true", help="Stop when Euclidean max_error is reached.")
    parser.add_argument("--max-error", type=float, default=5.0)
    parser.add_argument("--max-iter", type=int, default=10_000)
    parser.add_argument("--min-radius", type=int, default=1)
    parser.add_argument("--max-radius", type=int)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument(
        "--circles-per-iteration",
        type=int,
        default=1,
        help="Sample this many circles per iteration and keep the best improving one.",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--frames-dir", type=Path)
    parser.add_argument(
        "--process-output",
        type=Path,
        help="Process grid path. Defaults to process.png next to the generated output.",
    )
    parser.add_argument("--gui", action="store_true", help="Show live Tkinter visualization.")
    parser.add_argument(
        "--attempts-per-frame",
        type=int,
        default=25,
        help="Number of Monte Carlo iterations to run per GUI refresh.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    size = None
    if args.width is not None or args.height is not None:
        if args.width is None or args.height is None:
            raise ValueError("Both --width and --height are required when resizing.")
        size = (args.width, args.height)

    target = upload_image(args.target)
    if args.start is None:
        if size is not None:
            target = resize_image_array(target, size)
        start = np.ones_like(target, dtype=np.float32)
    else:
        start = upload_image(args.start)
        start, target = resize_to_same_dimensions(start, target, size=size)

    process_output = args.process_output or args.output.with_name("process.png")

    if args.gui:
        show_realtime_generation(
            start,
            target,
            converge=args.converge,
            max_error=args.max_error,
            max_iter=args.max_iter,
            min_radius=args.min_radius,
            max_radius=args.max_radius,
            alpha=args.alpha,
            circles_per_iteration=args.circles_per_iteration,
            seed=args.seed,
            attempts_per_frame=args.attempts_per_frame,
            output_path=args.output,
            process_output_path=process_output,
        )
    else:
        result = image_gen(
            start,
            target,
            converge=args.converge,
            max_error=args.max_error,
            max_iter=args.max_iter,
            min_radius=args.min_radius,
            max_radius=args.max_radius,
            alpha=args.alpha,
            circles_per_iteration=args.circles_per_iteration,
            seed=args.seed,
            save_every=args.save_every,
            output_dir=args.frames_dir,
        )
        save_image(result.image, args.output)
        save_process_grid(
            start,
            result.process_images,
            result.image,
            target,
            process_output,
        )
        print(
            "Done: "
            f"initial_error={result.initial_error:.6f}, "
            f"final_error={result.final_error:.6f}, "
            f"iterations={result.iterations}, "
            f"accepted={result.accepted}, "
            f"process_output={process_output}"
        )


if __name__ == "__main__":
    main()
