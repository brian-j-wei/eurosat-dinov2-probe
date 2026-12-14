# Failure modes (test set, draw 0)

## DINOv2 probe, 20 labels/class

| True | Predicted | Count | % of true class |
|---|---|---|---|
| AnnualCrop | PermanentCrop | 87 | 14.5% |
| SeaLake | Forest | 78 | 13.0% |
| River | Highway | 58 | 11.6% |
| Industrial | Highway | 30 | 6.0% |
| SeaLake | River | 29 | 4.8% |

## Small CNN, 20 labels/class

| True | Predicted | Count | % of true class |
|---|---|---|---|
| River | Highway | 245 | 49.0% |
| Industrial | Highway | 163 | 32.6% |
| Forest | SeaLake | 152 | 25.3% |
| HerbaceousVegetation | Highway | 144 | 24.0% |
| Industrial | Residential | 104 | 20.8% |

## DINOv2 probe, all labels/class

| True | Predicted | Count | % of true class |
|---|---|---|---|
| River | Highway | 21 | 4.2% |
| Highway | River | 14 | 2.8% |
| AnnualCrop | PermanentCrop | 13 | 2.2% |
| PermanentCrop | AnnualCrop | 10 | 2.0% |
| Highway | Industrial | 10 | 2.0% |

## Small CNN, all labels/class

| True | Predicted | Count | % of true class |
|---|---|---|---|
| PermanentCrop | HerbaceousVegetation | 26 | 5.2% |
| River | HerbaceousVegetation | 18 | 3.6% |
| River | Highway | 15 | 3.0% |
| Residential | Industrial | 13 | 2.2% |
| PermanentCrop | AnnualCrop | 13 | 2.6% |

## DINOv2 vs CNN agreement

| Labels/class | Both right | Only DINOv2 right | Only CNN right | Both wrong |
|---|---|---|---|---|
| 20 | 2911 | 1748 | 323 | 418 |
| all | 5032 | 159 | 156 | 53 |
