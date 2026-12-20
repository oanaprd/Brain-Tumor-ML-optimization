import sys, os
import finn.builder.build_dataflow as build
import finn.builder.build_dataflow_config as bc
T = "/home/oana/thesis/"
name, fps = sys.argv[1], int(sys.argv[2]); nver = int(sys.argv[3]) if len(sys.argv) > 3 else 0
tag = f"{name}_fps{fps}"; fold = f"{T}folds/{tag}.json"
assert os.path.exists(fold), "run fold_check.py first"
O, V = bc.DataflowOutputType, bc.VerificationStepType
extra = {}
if nver:
    extra = dict(verify_steps=[V.STITCHED_IP_RTLSIM],
                 verify_input_npy=f"{T}verify/{name}_in.npy",
                 verify_expected_output_npy=f"{T}verify/{name}_out.npy")
cfg = bc.DataflowBuildConfig(
    output_dir=f"{T}build_full_z2/{tag}" + ("_ver" if nver else ""),
    synth_clk_period_ns=10.0, board="Pynq-Z2",
    shell_flow_type=bc.ShellFlowType.VIVADO_ZYNQ,
    folding_config_file=fold,
    generate_outputs=[O.STITCHED_IP, O.ESTIMATE_REPORTS, O.RTLSIM_PERFORMANCE,
                      O.BITFILE, O.PYNQ_DRIVER, O.DEPLOYMENT_PACKAGE], **extra)
build.build_dataflow_cfg(f"{T}models/finn_{name}.onnx", cfg)
