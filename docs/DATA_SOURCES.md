# Dataset and provenance

## Source used in this project

[BoxCondition v1, publisher account ttttt on Roboflow](https://universe.roboflow.com/ttttt-xe3am/boxcondition-sfato/dataset/1).

The local export has **3,972 image files and 3,970 distinct SHA256 hashes**. Original split counts are 3,568 train, 302 validation and 102 test. Original labels describe broad damage, not the current puncture task.

The export metadata identifies version 20 April 2025 and export 30 November 2026. It declares CC BY 4.0. Some images contain stock watermarks; publisher metadata does not independently establish upstream ownership. Obtain the source separately, retain attribution, and keep raw images local.

- [Publisher README](../reports/midterm/source_dataset_readme.txt)
- [Export README](../reports/midterm/source_export_readme.txt)
- [Measured source and pilot audit](../reports/midterm/data_audit.json)
- [Main dataset labels, relative paths and checksums](../reports/main_dataset/v1/manifest.csv)

The original export uses broad damage labels. We retained 219 photographs after [task-specific screening](MAIN_DATASET_V1.md). The split column in the main manifest controls training, validation and testing. Folder names describe the original export only. All retained pilot photographs and their identified relatives belong to training.

Human labels were supplemented by AI-assisted contact-sheet screening for ambiguity and related images. The review did not establish independent expert agreement. Manual review of generated edits checked plausibility and preservation of the original label.

The [midterm report](MIDTERM_REVIEW.md) compares the three scientific studies that informed the method.
