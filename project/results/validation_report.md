# TrashNet validation report

Images: 2527

| Class | Images | Share |
|---|---:|---:|
| cardboard | 403 | 15.9% |
| glass | 501 | 19.8% |
| metal | 410 | 16.2% |
| paper | 594 | 23.5% |
| plastic | 482 | 19.1% |
| trash | 137 | 5.4% |

| Check | Result |
|---|---|
| all_expected_classes_present | PASS |
| no_unknown_class_folders | PASS |
| all_images_decode | PASS |
| no_duplicates_within_a_class (warning) | PASS |
| no_cross_class_duplicates (warning) | WARN: fixed by removal |

Image sizes: {'512x384': 2527}

Colour modes: {'RGB': 2527}

Exact duplicate groups (same file bytes): 3

- extra copies with the same label, removed: 0
- images whose identical copy has a different label, all removed: 6

Conflicting labels (same photo in two classes):

- glass:data/trashnet/images/glass/glass115.jpg = metal:data/trashnet/images/metal/metal91.jpg
- glass:data/trashnet/images/glass/glass176.jpg = plastic:data/trashnet/images/plastic/plastic152.jpg
- glass:data/trashnet/images/glass/glass389.jpg = plastic:data/trashnet/images/plastic/plastic332.jpg
