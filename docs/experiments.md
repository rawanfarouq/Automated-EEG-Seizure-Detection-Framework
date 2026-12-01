# Experiment index

All 49 supplied notebooks are listed below. The folder names encode pipeline type; names containing `10patients` indicate the additional held-out rotation in the classical research design. This mapping is based on directory structure and notebook configuration; inspect each notebook before running. The filenames are unchanged.

## 04_Machine_Learning/data_aug_Features

CL-B: signal-augmented features.

- [RF_ProcessedAugFeat.ipynb](../04_Machine_Learning/data_aug_Features/RF_ProcessedAugFeat.ipynb)
- [RF_ProcessedAugFeat_10patients.ipynb](../04_Machine_Learning/data_aug_Features/RF_ProcessedAugFeat_10patients.ipynb)
- [SVM_3Combos_5Fold_ProcessedAug_FAST.ipynb](../04_Machine_Learning/data_aug_Features/SVM_3Combos_5Fold_ProcessedAug_FAST.ipynb)
- [SVM_3Combos_5Fold_ProcessedAug_FAST_10patients.ipynb](../04_Machine_Learning/data_aug_Features/SVM_3Combos_5Fold_ProcessedAug_FAST_10patients.ipynb)
- [XGBoost_ProcessedAugFeat.ipynb](../04_Machine_Learning/data_aug_Features/XGBoost_ProcessedAugFeat.ipynb)
- [XGBoost_ProcessedAugFeat_10patients.ipynb](../04_Machine_Learning/data_aug_Features/XGBoost_ProcessedAugFeat_10patients.ipynb)

## 04_Machine_Learning/data_features

CL-A: original features.

- [RandomForest_Combined_Rejection_Clean.ipynb](../04_Machine_Learning/data_features/RandomForest_Combined_Rejection_Clean.ipynb)
- [RandomForest_Combined_Rejection_Clean_10patients.ipynb](../04_Machine_Learning/data_features/RandomForest_Combined_Rejection_Clean_10patients.ipynb)
- [RandomForest__Lyapunov_FFT__WORKED_ (1).ipynb](../04_Machine_Learning/data_features/RandomForest__Lyapunov_FFT__WORKED_%20%281%29.ipynb)
- [RandomForest__Lyapunov_FFT__WORKED__10patients.ipynb](../04_Machine_Learning/data_features/RandomForest__Lyapunov_FFT__WORKED__10patients.ipynb)
- [SVM_Combined_Rejection_Clean.ipynb](../04_Machine_Learning/data_features/SVM_Combined_Rejection_Clean.ipynb)
- [SVM_Combined_Rejection_Clean_10patients.ipynb](../04_Machine_Learning/data_features/SVM_Combined_Rejection_Clean_10patients.ipynb)
- [SVM__Lyapunov_FFT__WORKED__(1).ipynb](../04_Machine_Learning/data_features/SVM__Lyapunov_FFT__WORKED__%281%29.ipynb)
- [SVM__Lyapunov_FFT__WORKED__10patients.ipynb](../04_Machine_Learning/data_features/SVM__Lyapunov_FFT__WORKED__10patients.ipynb)
- [XGBoost_Combined_Rejection_Clean.ipynb](../04_Machine_Learning/data_features/XGBoost_Combined_Rejection_Clean.ipynb)
- [XGBoost_Combined_Rejection_Clean_10patients.ipynb](../04_Machine_Learning/data_features/XGBoost_Combined_Rejection_Clean_10patients.ipynb)
- [XGBoost__Lyapunov_FFT__WORKED_.ipynb](../04_Machine_Learning/data_features/XGBoost__Lyapunov_FFT__WORKED_.ipynb)
- [XGBoost__Lyapunov_FFT__WORKED__10patients.ipynb](../04_Machine_Learning/data_features/XGBoost__Lyapunov_FFT__WORKED__10patients.ipynb)

## 04_Machine_Learning/data_features_aug

CL-C: feature augmentation.

- [RF_3Combos_5Fold_FeatAUG.ipynb](../04_Machine_Learning/data_features_aug/RF_3Combos_5Fold_FeatAUG.ipynb)
- [RF_3Combos_5Fold_FeatAUG_10patients.ipynb](../04_Machine_Learning/data_features_aug/RF_3Combos_5Fold_FeatAUG_10patients.ipynb)
- [SVM_3Combos_5Fold_FeatAUG_fixed.ipynb](../04_Machine_Learning/data_features_aug/SVM_3Combos_5Fold_FeatAUG_fixed.ipynb)
- [SVM_3Combos_5Fold_FeatAUG_fixed_10patients.ipynb](../04_Machine_Learning/data_features_aug/SVM_3Combos_5Fold_FeatAUG_fixed_10patients.ipynb)
- [XGBoost_3Combos_5Fold_FeatAUG.ipynb](../04_Machine_Learning/data_features_aug/XGBoost_3Combos_5Fold_FeatAUG.ipynb)
- [XGBoost_3Combos_5Fold_FeatAUG_10patients.ipynb](../04_Machine_Learning/data_features_aug/XGBoost_3Combos_5Fold_FeatAUG_10patients.ipynb)

## 05_Deep_Learning/processed_aug

DL-A: original and precomputed signal-augmented seizure windows plus online MixUp.

- [CNNTransformer_AugOrig_ResNet__nnUnet_UNIFIED (1).ipynb](../05_Deep_Learning/processed_aug/CNNTransformer_AugOrig_ResNet__nnUnet_UNIFIED%20%281%29.ipynb)

## 05_Deep_Learning/processed_only

DL-B: original signals without precomputed signal augmentation; online MixUp retained.

- [FullPipeline_CNN_SEResNetTransformer_nnUnet_Triage_(ALL_WORKED) (1).ipynb](../05_Deep_Learning/processed_only/FullPipeline_CNN_SEResNetTransformer_nnUnet_Triage_%28ALL_WORKED%29%20%281%29.ipynb)

## 06_Full_Train/Classical Models/data_aug_features

CL-B: signal-augmented features.

- [RandomForest_FullTrain_Test_ProcessedAugFeat.ipynb](../06_Full_Train/Classical%20Models/data_aug_features/RandomForest_FullTrain_Test_ProcessedAugFeat.ipynb)
- [SVM_3Combos_5Fold_ProcessedAug_FAST_10patients_FULLTRAIN.ipynb](../06_Full_Train/Classical%20Models/data_aug_features/SVM_3Combos_5Fold_ProcessedAug_FAST_10patients_FULLTRAIN.ipynb)
- [SVM_FullTrain_Test_3Combos_ProcessedAug.ipynb](../06_Full_Train/Classical%20Models/data_aug_features/SVM_FullTrain_Test_3Combos_ProcessedAug.ipynb)
- [XGBoost_ProcessedAugFeat_10patients_FULLTRAIN.ipynb](../06_Full_Train/Classical%20Models/data_aug_features/XGBoost_ProcessedAugFeat_10patients_FULLTRAIN.ipynb)
- [XGBoost_ProcessedAugFeat_FullTrain_Test.ipynb](../06_Full_Train/Classical%20Models/data_aug_features/XGBoost_ProcessedAugFeat_FullTrain_Test.ipynb)

## 06_Full_Train/Classical Models/data_features

CL-A: original features.

- [RandomForest_Combined_Rejection_Clean_10patients_FULLTRAIN.ipynb](../06_Full_Train/Classical%20Models/data_features/RandomForest_Combined_Rejection_Clean_10patients_FULLTRAIN.ipynb)
- [RandomForest_FullTrain_Test_Combined_ALL_rejection.ipynb](../06_Full_Train/Classical%20Models/data_features/RandomForest_FullTrain_Test_Combined_ALL_rejection.ipynb)
- [RandomForest_FullTrain_Test_Lyapunov_FFT.ipynb](../06_Full_Train/Classical%20Models/data_features/RandomForest_FullTrain_Test_Lyapunov_FFT.ipynb)
- [RandomForest__Lyapunov_FFT__WORKED__10patients_FULLTRAIN.ipynb](../06_Full_Train/Classical%20Models/data_features/RandomForest__Lyapunov_FFT__WORKED__10patients_FULLTRAIN.ipynb)
- [SVM_Combined_Rejection_Clean_10patients_FULLTRAIN.ipynb](../06_Full_Train/Classical%20Models/data_features/SVM_Combined_Rejection_Clean_10patients_FULLTRAIN.ipynb)
- [SVM_FullTrain_Test_Combined_ALL_rejection.ipynb](../06_Full_Train/Classical%20Models/data_features/SVM_FullTrain_Test_Combined_ALL_rejection.ipynb)
- [SVM_FullTrain_Test_Lyapunov_FFT.ipynb](../06_Full_Train/Classical%20Models/data_features/SVM_FullTrain_Test_Lyapunov_FFT.ipynb)
- [SVM__Lyapunov_FFT__WORKED__10patients_FULLTRAIN.ipynb](../06_Full_Train/Classical%20Models/data_features/SVM__Lyapunov_FFT__WORKED__10patients_FULLTRAIN.ipynb)
- [XGBoost_FullTrain_Test_Combined_ALL_rejection.ipynb](../06_Full_Train/Classical%20Models/data_features/XGBoost_FullTrain_Test_Combined_ALL_rejection.ipynb)
- [XGBoost_FullTrain_Test_Combined_ALL_rejection_10patients.ipynb](../06_Full_Train/Classical%20Models/data_features/XGBoost_FullTrain_Test_Combined_ALL_rejection_10patients.ipynb)
- [XGBoost_LyaFFT_FullTrain_Lypanouv_FFT.ipynb](../06_Full_Train/Classical%20Models/data_features/XGBoost_LyaFFT_FullTrain_Lypanouv_FFT.ipynb)
- [XGBoost__Lyapunov_FFT__WORKED__10patients_FULLTRAIN.ipynb](../06_Full_Train/Classical%20Models/data_features/XGBoost__Lyapunov_FFT__WORKED__10patients_FULLTRAIN.ipynb)

## 06_Full_Train/Classical Models/data_features_aug

CL-C: feature augmentation.

- [RandomForest_FullTrain_Test_3Combos_FeatAUG.ipynb](../06_Full_Train/Classical%20Models/data_features_aug/RandomForest_FullTrain_Test_3Combos_FeatAUG.ipynb)
- [SVM_3Combos_5Fold_FeatAUG_fixed_10patients_FULLTRAIN.ipynb](../06_Full_Train/Classical%20Models/data_features_aug/SVM_3Combos_5Fold_FeatAUG_fixed_10patients_FULLTRAIN.ipynb)
- [SVM_FullTrain_Test_3Combos_FeatAUG.ipynb](../06_Full_Train/Classical%20Models/data_features_aug/SVM_FullTrain_Test_3Combos_FeatAUG.ipynb)
- [XGBoost_3Combos_5Fold_FeatAUG_10patients_FULLTRAIN.ipynb](../06_Full_Train/Classical%20Models/data_features_aug/XGBoost_3Combos_5Fold_FeatAUG_10patients_FULLTRAIN.ipynb)
- [XGBoost_3Combos_FullTrain.ipynb](../06_Full_Train/Classical%20Models/data_features_aug/XGBoost_3Combos_FullTrain.ipynb)

## 06_Full_Train/Deep Models

Deep full-training experiments.

- [ALL_MODELS_FullTrain_Combined_(2worked) (1).ipynb](../06_Full_Train/Deep%20Models/ALL_MODELS_FullTrain_Combined_%282worked%29%20%281%29.ipynb)
