# Dataset and provenance

## Source used in this project

[BoxCondition v1, publisher account ttttt on Roboflow](https://universe.roboflow.com/ttttt-xe3am/boxcondition-sfato/dataset/1).

The local export has **3,972 image files and 3,970 distinct SHA256 hashes**. Original split counts are 3,568 train, 302 validation and 102 test. Original labels describe broad damage, not the current puncture task.

The export metadata identifies version 20 April 2025 and export 30 November 2026. It declares CC BY 4.0. Some images contain stock watermarks; publisher metadata does not independently establish upstream ownership. Obtain the source separately, retain attribution, and keep raw images local.

- [Publisher README](../reports/midterm/source_dataset_readme.txt)
- [Export README](../reports/midterm/source_export_readme.txt)
- [Measured source and pilot audit](../reports/midterm/data_audit.json)
- [Reviewed labels, source-relative paths and checksums](../reports/midterm/reviewed_manifest.csv)

All 139 reviewed pilot images match the original export by hash. Of these, 82 were retained: 53 positives and 29 negatives, organized into 66 conservative groups. The 33 uncertain cases and 24 additional ambiguous cases are held. Original train/valid/test names record provenance; the revised task uses three grouped development folds.

These data have already been used for development. An untouched final test set has not yet been established.

## Scientific references and course requirements

The [midterm report](MIDTERM_REVIEW.md) contains the reviewed three-paper comparison (Kim & Lee 2024, Parcel3D 2023 and DefectFill 2025), full primary-source links, and the interpretation for this project. These are related work, not additional training datasets.

- [Midterm presentation requirements](https://www.apartsin.com/teaching/guides/midterm-presentation.html)
- [Project requirements](https://www.apartsin.com/teaching/guides/project-requirements.html)
- [Assessment criteria](https://www.apartsin.com/teaching/guides/project-assessment-criteria.html)
- [Synthetic data guide](https://www.apartsin.com/teaching/guides/synthetic-data-generation.html)
- [EDA guide](https://www.apartsin.com/teaching/guides/eda-for-synthetic-datasets.html)
