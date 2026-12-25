# Custom PyTorch Model (TabularResNet)

Set `model.architecture: "resnet_model:build_tabular_resnet"` in `pipeline.yaml`.

Run demo:

    python examples/custom_resnet/run_demo.py --compression fp16
    python examples/custom_resnet/run_demo.py --compression subbit --device cuda
    PYTHONPATH=examples/custom_resnet deltavram train --config examples/custom_resnet/pipeline.yaml
