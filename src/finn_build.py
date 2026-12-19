import sys
import finn.builder.build_dataflow as build
import finn.builder.build_dataflow_config as bc

name, fps = sys.argv[1], int(sys.argv[2])
standalone = len(sys.argv) > 3 and sys.argv[3] == "standalone"
tag = f"{name}_fps{fps}" + ("_sa" if standalone else "")
O = bc.DataflowOutputType
cfg = bc.DataflowBuildConfig(
    output_dir=f"/home/oana/thesis/build_full_z2/{tag}",
    synth_clk_period_ns=10.0,
    board="Pynq-Z2",
    shell_flow_type=bc.ShellFlowType.VIVADO_ZYNQ,
    folding_config_file="/home/oana/thesis/fold_fcsmall_2000.json",
    standalone_thresholds=standalone,
    generate_outputs=[O.STITCHED_IP, O.ESTIMATE_REPORTS, O.RTLSIM_PERFORMANCE,
                      O.BITFILE, O.PYNQ_DRIVER, O.DEPLOYMENT_PACKAGE],
)
build.build_dataflow_cfg(f"/home/oana/thesis/models/finn_{name}.onnx", cfg)
