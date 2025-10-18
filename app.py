import gradio as gr
import pandas as pd

CLASSIFICATION_DATA = {
    "Model": [
        "ResNet-50", "ViT-Base", "Swin-T", "InceptionV3", "SqueezeNet",
        "ResNet-50", "ViT-Base", "Swin-T", "InceptionV3", "SqueezeNet",
        "ResNet-50", "ViT-Base", "Swin-T", "InceptionV3", "SqueezeNet",
    ],
    "Organization": [
        "Microsoft", "Google", "Microsoft", "Google", "DeepMind",
        "Microsoft", "Google", "Microsoft", "Google", "DeepMind",
        "Microsoft", "Google", "Microsoft", "Google", "DeepMind",
    ],
    "Dataset": [
        "DoMars16", "DoMars16", "DoMars16", "DoMars16", "DoMars16",
        "Atmospheric Dust", "Atmospheric Dust", "Atmospheric Dust", "Atmospheric Dust", "Atmospheric Dust",
        "Martian Frost", "Martian Frost", "Martian Frost", "Martian Frost", "Martian Frost",
    ],
    "Accuracy": [
        92.5, 94.2, 95.8, 93.1, 89.7,
        88.3, 90.1, 91.5, 89.8, 87.2,
        85.6, 87.9, 88.4, 86.7, 84.3,
    ],
    "F1-Score": [
        91.8, 93.5, 94.9, 92.4, 88.6,
        87.5, 89.2, 90.7, 88.9, 86.3,
        84.8, 86.9, 87.5, 85.8, 83.4,
    ],
}

DETECTION_DATA = {
    "Model": [
        "Faster R-CNN", "YOLOv5", "DETR", "RetinaNet", "SSD",
        "Faster R-CNN", "YOLOv5", "DETR", "RetinaNet", "SSD",
        "Faster R-CNN", "YOLOv5", "DETR", "RetinaNet", "SSD",
    ],
    "Organization": [
        "Meta", "Ultralytics", "Meta", "Meta", "Google",
        "Meta", "Ultralytics", "Meta", "Meta", "Google",
        "Meta", "Ultralytics", "Meta", "Meta", "Google",
    ],
    "Dataset": [
        "Mars Crater", "Mars Crater", "Mars Crater", "Mars Crater", "Mars Crater",
        "Rover Component", "Rover Component", "Rover Component", "Rover Component", "Rover Component",
        "Geological Feature", "Geological Feature", "Geological Feature", "Geological Feature", "Geological Feature",
    ],
    "mAP": [
        78.5, 80.2, 82.1, 79.3, 77.8,
        75.6, 77.3, 78.9, 76.7, 75.1,
        73.4, 75.1, 76.7, 74.5, 73.0,
    ],
    "IoU": [
        0.72, 0.74, 0.76, 0.73, 0.71,
        0.69, 0.71, 0.73, 0.70, 0.68,
        0.67, 0.69, 0.71, 0.68, 0.67,
    ],
}

SEGMENTATION_DATA = {
    "Model": [
        "U-Net", "DeepLabV3+", "Mask R-CNN", "SegFormer", "HRNet",
        "U-Net", "DeepLabV3+", "Mask R-CNN", "SegFormer", "HRNet",
        "U-Net", "DeepLabV3+", "Mask R-CNN", "SegFormer", "HRNet",
    ],
    "Organization": [
        "OpenAI", "Google", "Meta", "NVIDIA", "Microsoft",
        "OpenAI", "Google", "Meta", "NVIDIA", "Microsoft",
        "OpenAI", "Google", "Meta", "NVIDIA", "Microsoft",
    ],
    "Dataset": [
        "Mars Terrain", "Mars Terrain", "Mars Terrain", "Mars Terrain", "Mars Terrain",
        "Dust Storm", "Dust Storm", "Dust Storm", "Dust Storm", "Dust Storm",
        "Geological Feature", "Geological Feature", "Geological Feature", "Geological Feature", "Geological Feature",
    ],
    "Dice Score": [
        0.85, 0.87, 0.88, 0.86, 0.84,
        0.82, 0.84, 0.85, 0.83, 0.82,
        0.81, 0.83, 0.84, 0.82, 0.81,
    ],
    "IoU": [
        0.74, 0.76, 0.78, 0.75, 0.73,
        0.70, 0.72, 0.74, 0.71, 0.70,
        0.68, 0.70, 0.72, 0.69, 0.68,
    ],
}


def filter_and_search(df, search, datasets, models, organizations, columns):
    filtered = df.copy()

    if search:
        mask = filtered.apply(lambda row: row.astype(str).str.contains(search, case=False).any(), axis=1)
        filtered = filtered[mask]

    if datasets:
        filtered = filtered[filtered["Dataset"].isin(datasets)]
    if models:
        filtered = filtered[filtered["Model"].isin(models)]
    if organizations:
        filtered = filtered[filtered["Organization"].isin(organizations)]

    if columns:
        display_cols = [col for col in columns if col in filtered.columns]
        filtered = filtered[display_cols]

    return filtered


def build_tab(data, name):
    df = pd.DataFrame(data)
    datasets = sorted(df["Dataset"].unique().tolist())
    models = sorted(df["Model"].unique().tolist())
    organizations = sorted(df["Organization"].unique().tolist())
    metric_cols = [col for col in df.columns if col not in ["Model", "Organization", "Dataset"]]
    all_cols = ["Model", "Organization", "Dataset"] + metric_cols

    with gr.TabItem(name, elem_id="llm-benchmark-tab-table"):
        with gr.Row():
            with gr.Column(scale=4):
                search_bar = gr.Textbox(
                    label="Search",
                    placeholder="Separate multiple queries with ';'",
                    elem_id="search-bar"
                )

                col_selector = gr.CheckboxGroup(
                    choices=all_cols,
                    value=all_cols,
                    label="Select Columns to Display:",
                    elem_classes="column-select"
                )

                table = gr.Dataframe(
                    value=df,
                    wrap=True,
                    interactive=False,
                    elem_id="leaderboard-table"
                )

            with gr.Column(scale=1):
                gr.Markdown("**Model types**")
                model_filter = gr.CheckboxGroup(
                    choices=models,
                    value=models,
                    label="",
                    elem_classes="filter-group"
                )

                gr.Markdown("**Organizations**")
                org_filter = gr.CheckboxGroup(
                    choices=organizations,
                    value=organizations,
                    label="",
                    elem_classes="filter-group"
                )

                gr.Markdown("**Datasets**")
                dataset_filter = gr.CheckboxGroup(
                    choices=datasets,
                    value=datasets,
                    label="",
                    elem_classes="filter-group"
                )

        def update(search, ds, md, org, cols):
            return filter_and_search(df, search, ds, md, org, cols)

        search_bar.change(update, [search_bar, dataset_filter, model_filter, org_filter, col_selector], table)
        dataset_filter.change(update, [search_bar, dataset_filter, model_filter, org_filter, col_selector], table)
        model_filter.change(update, [search_bar, dataset_filter, model_filter, org_filter, col_selector], table)
        org_filter.change(update, [search_bar, dataset_filter, model_filter, org_filter, col_selector], table)
        col_selector.change(update, [search_bar, dataset_filter, model_filter, org_filter, col_selector], table)


custom_css = """
.markdown-text {
    font-size: 16px !important;
}

#leaderboard-table {
    margin-top: 15px;
}

#search-bar-table-box > div:first-child {
    background: none;
    border: none;
}

#search-bar {
    padding: 0px;
}

table td:first-child,
table th:first-child {
    max-width: 400px;
    overflow: auto;
    white-space: nowrap;
}

.tab-buttons button {
    font-size: 20px;
}

.filter-group {
    margin-bottom: 1em;
}

.filter-group label {
    font-size: 14px;
}

.column-select {
    margin-bottom: 1.5em;
}

.column-select label {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5em;
}

/* Styling for the column select checkboxes to display in rows */
.column-select label > span {
    display: inline-flex;
    align-items: center;
}
"""

TITLE = """<h1 align="center" id="space-title">Mars Vision Leaderboard</h1>"""

INTRO = """
A comprehensive benchmark for evaluating computer vision models on Mars-specific datasets.
This leaderboard tracks model performance across three key tasks: classification, segmentation, and object detection.
"""

demo = gr.Blocks(css=custom_css, title="Mars Vision Leaderboard")
with demo:
    gr.HTML(TITLE)
    gr.Markdown(INTRO, elem_classes="markdown-text")

    with gr.Tabs(elem_classes="tab-buttons"):
        build_tab(CLASSIFICATION_DATA, "🏅 Classification")
        build_tab(SEGMENTATION_DATA, "🏅 Segmentation")
        build_tab(DETECTION_DATA, "🏅 Object Detection")

        with gr.TabItem("📝 Submit", elem_id="submit-tab"):
            gr.Markdown("""
            # Submit Your Model Results

            To submit your model's results to the Mars Vision Leaderboard, please provide the following information.
            All submissions will be reviewed before being added to the leaderboard.

            **After filling out this form, click "Generate Submission Text" and then open a discussion on this Space's Community tab with the generated text.**
            """)

            with gr.Row():
                with gr.Column():
                    submit_task = gr.Dropdown(
                        choices=["Classification", "Segmentation", "Object Detection"],
                        label="Task Type",
                        info="Select the task category"
                    )
                    submit_model = gr.Textbox(
                        label="Model Name",
                        placeholder="e.g., ResNet-50",
                        info="Name of your model"
                    )
                    submit_org = gr.Textbox(
                        label="Organization",
                        placeholder="e.g., Microsoft, Google",
                        info="Your organization or affiliation"
                    )
                    submit_dataset = gr.Textbox(
                        label="Dataset",
                        placeholder="e.g., DoMars16, Mars Crater",
                        info="Dataset used for evaluation"
                    )

                with gr.Column():
                    submit_metrics = gr.Textbox(
                        label="Metrics (JSON format)",
                        placeholder='{"Accuracy": 95.8, "F1-Score": 94.9}',
                        info="Provide metrics in JSON format",
                        lines=3
                    )
                    submit_paper = gr.Textbox(
                        label="Paper Link (Optional)",
                        placeholder="https://arxiv.org/abs/...",
                        info="Link to your research paper"
                    )
                    submit_code = gr.Textbox(
                        label="Code Repository (Optional)",
                        placeholder="https://github.com/...",
                        info="Link to your code repository"
                    )
                    submit_email = gr.Textbox(
                        label="Contact Email",
                        placeholder="your.email@example.com",
                        info="We'll contact you about your submission"
                    )

            submit_notes = gr.Textbox(
                label="Additional Notes (Optional)",
                placeholder="Training details, hyperparameters, reproduction instructions...",
                lines=4,
                info="Any additional information"
            )

            generate_btn = gr.Button("Generate Submission Text", variant="primary", size="lg")
            submission_output = gr.Textbox(
                label="Copy this text and create a new discussion in the Community tab",
                lines=15,
                interactive=True
            )

            gr.Markdown("""
            ### How to submit:
            1. Fill out the form above
            2. Click "Generate Submission Text"
            3. Copy the generated text
            4. Go to the [Community tab](https://huggingface.co/spaces/gremlin97/MarsBoard/discussions)
            5. Click "New discussion"
            6. Paste the text and submit

            We'll review your submission and add it to the leaderboard if approved.
            """)

            def generate_submission_text(task, model, org, dataset, metrics, paper, code, email, notes):
                if not all([task, model, org, dataset, metrics, email]):
                    return "❌ Error: Please fill in all required fields (Task Type, Model Name, Organization, Dataset, Metrics, Contact Email)"

                submission_text = f"""## New Model Submission

**Task Type:** {task}
**Model Name:** {model}
**Organization:** {org}
**Dataset:** {dataset}

### Metrics
```json
{metrics}
```

### Links
- **Paper:** {paper if paper else "N/A"}
- **Code:** {code if code else "N/A"}

### Contact
**Email:** {email}

### Additional Notes
{notes if notes else "N/A"}

---
*Please review this submission for inclusion in the Mars Vision Leaderboard.*
"""
                return submission_text

            generate_btn.click(
                generate_submission_text,
                inputs=[submit_task, submit_model, submit_org, submit_dataset, submit_metrics,
                       submit_paper, submit_code, submit_email, submit_notes],
                outputs=submission_output
            )

if __name__ == "__main__":
    demo.launch()
