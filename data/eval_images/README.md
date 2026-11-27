# Evaluation images

Put permissioned images here named `eval-01.jpg` ... `eval-10.jpg`, matching
`image_path` in `data/vlm_eval_labels.json`. Each image should show what that
item's `description` and `expected` labels say. If an image differs, edit the
labels to match the image; never edit labels to match model output.

Sources: your own photos of a property you are allowed to film, or openly
licensed stock images. Do not use private footage of identifiable people.
Images are gitignored by default; commit them only if their licence allows.

Run:

    ollama pull qwen3-vl:8b
    python -m drone_agent.evaluate --labels data/vlm_eval_labels.json --analyzer ollama --out vlm_eval_report.json
