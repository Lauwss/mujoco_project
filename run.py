"""工厂分拣项目的演示、验收和诊断入口。"""

import argparse


POLICY_CHOICES = ("baseline", "baseline-pid", "direct-track", "direct-track-pid", "mixed-posture")


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("回合数必须大于零")
    return result


def main():
    parser = argparse.ArgumentParser(description="运行分拣演示、验收或诊断")
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo", help="运行分拣演示")
    demo.add_argument("--scene", choices=("factory", "pipeline", "pipeline-mixed", "static"), default="factory")
    demo.add_argument(
        "--policy", choices=POLICY_CHOICES, default=None,
        help="抓取策略，baseline-pid 在原状态机上使用 PID，direct-track-pid 只在直接追踪时使用 PID，pipeline-mixed 默认 mixed-posture",
    )
    demo.add_argument("--episodes", type=positive_int, default=1)
    demo.add_argument("--cycles", type=positive_int, help="pipeline 每工位处理件数，默认无窗 3 件、有窗持续运行")
    demo.add_argument("--cans-per-color", type=positive_int, default=1, help="每个颜色同时在途的罐头数量，仅 pipeline 演示使用")
    demo.add_argument("--seed", type=int, help="演示随机种子")
    demo.add_argument("--belt-speed", type=float, default=None, help="工厂传送带速度，单位 m/s")
    demo.add_argument("--no-viewer", action="store_true", help="无窗口运行")
    demo.add_argument("--record", action="store_true", help="录制最后一回合")

    benchmark = commands.add_parser("benchmark", help="在三档带速下评估单罐或混合形态分拣")
    benchmark.add_argument("--scene", choices=("factory", "pipeline-mixed"), default="factory")
    benchmark.add_argument("--policy", choices=POLICY_CHOICES, default=None)
    benchmark.add_argument("--episodes", type=positive_int, default=8, help="每档带速的回合数")

    trace = commands.add_parser("trace", help="记录并回放分拣策略的每个控制步")
    trace.add_argument("--scene", choices=("factory", "static"), default="factory")
    trace.add_argument("--belt-speed", type=float, help="工厂传送带速度，单位 m/s")
    trace.add_argument("--policy", choices=POLICY_CHOICES, default="baseline")
    trace.add_argument("--compare-policy", choices=POLICY_CHOICES, help="用同一个初始状态跑第二种策略")
    trace.add_argument("--seed", type=int, default=0)
    trace.add_argument("--output", help="HTML 保存路径，默认输出到 results/")

    commands.add_parser("verify", help="验收工厂传送带")
    commands.add_parser("diagnose", help="诊断静态分拣策略")
    commands.add_parser("reachability", help="检查静态任务的候选位置可达性")
    commands.add_parser("check-env", help="检查仿真依赖和离屏渲染")
    args = parser.parse_args()

    if args.command in ("demo", "benchmark", "trace"):
        if args.command in ("demo", "trace") and args.scene == "static" and args.belt_speed is not None:
            parser.error("--belt-speed 适用于带传送带的场景")
        if args.command == "demo" and args.cycles is not None and args.scene not in ("pipeline", "pipeline-mixed"):
            parser.error("--cycles 仅适用于 pipeline")
        if args.command == "demo" and args.cans_per_color != 1 and args.scene not in ("pipeline", "pipeline-mixed"):
            parser.error("--cans-per-color 仅适用于 pipeline")
        if args.command == "demo" and args.seed is not None and not 0 <= args.seed < 2**32:
            parser.error("--seed 必须在 0 到 4294967295 之间")
        if args.command == "trace" and not 0 <= args.seed < 2**32:
            parser.error("--seed 必须在 0 到 4294967295 之间")
        if args.policy is None:
            args.policy = "mixed-posture" if getattr(args, "scene", None) == "pipeline-mixed" else "baseline"
        from policies.baseline_pid import BaselinePIDPolicy
        from policies.direct_track_pid import DirectTrackPIDPolicy
        from policies.pickplace import DirectTrackPolicy, PickPlacePolicy
        from policies.posture_pickplace import MixedPosturePolicy

        policy_factories = {
            "baseline": PickPlacePolicy,
            "baseline-pid": BaselinePIDPolicy,
            "direct-track": DirectTrackPolicy,
            "direct-track-pid": DirectTrackPIDPolicy,
            "mixed-posture": MixedPosturePolicy,
        }
        policy_factory = policy_factories[args.policy]
        if args.command == "demo" and args.policy == "mixed-posture" and args.cans_per_color > 1:
            from policies.posture_pickplace import busy_mixed_policy

            policy_factory = busy_mixed_policy
        if args.command == "benchmark":
            if args.scene == "pipeline-mixed":
                from scripts.benchmark import run_mixed_benchmark

                run_mixed_benchmark(policy_factory, args.episodes)
            else:
                from scripts.benchmark import run_benchmark

                run_benchmark(policy_factory, args.episodes)
        elif args.command == "trace":
            from scripts.control_trace import run_trace

            selected = [args.policy]
            if args.compare_policy is not None:
                selected.append(args.compare_policy)
            run_trace(
                args.scene, [(name, policy_factories[name]) for name in selected],
                belt_speed=args.belt_speed, seed=args.seed, output=args.output,
            )
        else:
            from scripts.demo import run_demo

            if args.seed is not None:
                import numpy as np

                np.random.seed(args.seed)
            run_demo(
                args.scene, args.episodes, viewer=not args.no_viewer,
                record=args.record, belt_speed=args.belt_speed,
                policy_factory=policy_factory, cycles=args.cycles,
                cans_per_color=args.cans_per_color,
            )
    elif args.command == "verify":
        from scripts.diagnostics import verify

        return verify()
    elif args.command == "diagnose":
        from scripts.diagnostics import diagnose

        diagnose()
    elif args.command == "reachability":
        from scripts.diagnostics import reachability

        reachability()
    else:
        from scripts.diagnostics import check_env

        check_env()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
