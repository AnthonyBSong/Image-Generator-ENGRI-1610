# MIST Image Generator

This program approximates a target image using Monte Carlo optimization. It repeatedly draws a random colored circle at a random location and keeps the circle only if the modified image is closer to the target image.

## Usage

Start from a white canvas and run for a fixed number of iterations:

```bash
python3 drawer.py target.jpg output.png --max-iter 10000 --width 256 --height 256
```

Start from another image, such as a dog image, and transform toward the target:

```bash
python3 drawer.py cat.jpg output.png --start dog.jpg --max-iter 20000 --width 256 --height 256
```

Stop early once the Euclidean distance is small enough. By default, `--converge` uses `--max-error 5.0`:

```bash
python3 drawer.py cat.jpg output.png --start dog.jpg --converge --max-iter 50000
```

Sample several random circles each iteration and keep the best improving one:

```bash
python3 drawer.py cat.jpg output.png --start dog.jpg --max-iter 20000 --circles-per-iteration 20
```

Save intermediate frames:

```bash
python3 drawer.py cat.jpg output.png --save-every 1000 --frames-dir frames
```

Open the live Tkinter viewer:

```bash
python3 drawer.py cat.jpg output.png --start dog.jpg --gui --max-iter 20000 --circles-per-iteration 20
```

The viewer shows the initial image, the live generated image, and the final target image. The top bar reports iterations, accepted circles, and Euclidean distance.

## Main Function

```python
result = image_gen(
    start_image,
    target_image,
    converge=False,
    max_error=5.0,
    max_iter=10000,
    circles_per_iteration=20,
)
```

Use `converge=True` to stop when `max_error` is reached. Use `converge=False` to run exactly up to `max_iter`.

For live visualization from Python, call:

```python
show_realtime_generation(start_image, target_image, max_iter=20000)
```
