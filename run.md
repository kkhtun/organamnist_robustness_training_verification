### Setup

Used separate venv for model training and verification to avoid package conflicts
e.g venv-vehicle, venv-pytorch-gpu

### Vehicle Command

vehicle verify \
 --specification spec.vcl \
 --network classifier:models/organamnist_mlp.onnx \
 --parameter epsilon:0.003 \
 --dataset trainingImages:datasets/10-images.idx \
 --dataset trainingLabels:datasets/10-labels.idx \
 --verifier Marabou \
 --property robust
