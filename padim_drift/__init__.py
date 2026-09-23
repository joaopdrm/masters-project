"""Núcleo do método: extração de características por camada, PaDiM,
caracterização do desvio por camada intermediária e adaptador leve.

Módulos:
  feature_extractor   FeatureExtractor (backbone congelado com forward hooks)
  padim_model         PaDiMModel (Gaussianas por posição espacial)
  drift_detector      DriftDetector (uma Gaussiana por camada, distância de Mahalanobis)
  trainer_finetune    PartialFineTuner (ChannelAdapter + EWC)
  inference_pipeline  InferencePipeline (liga os componentes acima)
"""
