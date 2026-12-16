import sys
import finn.builder.build_dataflow as build
import finn.builder.build_dataflow_config as bc

name, fps = sys.argv[1], int(sys.argv[2])
cfg = bc.DataflowBuildConfig(
    output_dir=f"/home/oana/thesis/build/{name}_fps{fps}",
    synth_clk_period_ns=10.0,
    board="Pynq-Z1",
    target_fps=fps,
    generate_outputs=[bc.DataflowOutputType.ESTIMATE_REPORTS],
    steps=bc.estimate_only_dataflow_steps,
)
build.build_dataflow_cfg(f"/home/oana/thesis/models/finn_{name}.onnx", cfg)
