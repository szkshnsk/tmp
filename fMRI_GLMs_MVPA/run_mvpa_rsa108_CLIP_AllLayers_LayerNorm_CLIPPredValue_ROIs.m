function run_mvpa_rsa108_CLIP_AllLayers_LayerNorm_CLIPPredValue_ROIs
% ROI RSA for six CLIP layers plus participant-specific predicted value.
%
% This invokes the shared AllLayers ROI implementation with the seventh
% target enabled. Predicted subjective values are generated independently
% for each participant using the same unique-image-level, five-fold OOF
% ridge procedure as run_mvpa_rsa008_CLIP_AllLayers_CLIPPredValue.

run_mvpa_rsa104_CLIP_AllLayers_LayerNorm_ROIs(true)

end
