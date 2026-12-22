# Dataset

**State Farm Distracted Driver Detection**, https://www.kaggle.com/c/state-farm-distracted-driver-detection

The images are not included here, because their use is governed by the competition rules. Sign in to Kaggle, accept the rules, download the data and unzip it into this folder:

```
data/
  driver_imgs_list.csv      driver, class and file name of each labelled image
  imgs/train/c0 ... c9      labelled images, one folder per class
```

The unlabelled `imgs/test` folder is not used.

| Code | Activity | Images |
|---|---|---|
| c0 | safe driving | 2,489 |
| c1 | texting, right hand | 2,267 |
| c2 | talking on the phone, right hand | 2,317 |
| c3 | texting, left hand | 2,346 |
| c4 | talking on the phone, left hand | 2,326 |
| c5 | operating the radio | 2,312 |
| c6 | drinking | 2,325 |
| c7 | reaching behind | 2,002 |
| c8 | hair and makeup | 1,911 |
| c9 | talking to a passenger | 2,129 |
| | **Total** | **22,424** |

The experiment recounts the images and saves the numbers in `outputs/results/run_info.json`.
