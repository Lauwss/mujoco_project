"""工厂分拣项目的演示、验收和诊断入口。"""

import argparse


POLICY_CHOICES = ("baseline", "baseline-pid", "direct-track", "mixed-posture")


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
        help="baseline 分阶段抓取，baseline-pid 在各阶段使用 PID，direct-track 在直接追踪时使用 PID，pipeline-mixed 默认 mixed-posture",
    )
    demo.add_argument("--episodes", type=positive_int, default=1)
    demo.add_argument("--cycles", type=positive_int, help="pipeline 每工位处理件数，默认无窗 3 件、有窗持续运行")
    demo.add_argument("--cans-per-color", type=positive_int, default=1, help="每个颜色同时在途的罐头数量，仅 pipeline 演示使用")
    demo.add_argument("--belt-speed", type=float, default=None, help="工厂传送带速度，单位 m/s")
    demo.add_argument("--no-viewer", action="store_true", help="无窗口运行")
    demo.add_argument("--record", action="store_true", help="录制最后一回合")

    benchmark = commands.add_parser("benchmark", help="单罐验收或三臂连续分拣")
    benchmark.add_argument("--scene", choices=("factory", "pipeline", "pipeline-mixed"), default="factory")
    benchmark.add_argument("--policy", choices=POLICY_CHOICES, default=None)
    benchmark.add_argument("--episodes", type=positive_int, help="factory 默认每档 8 回合，pipeline 默认 1 轮")
    for command in (benchmark, demo):
        stream = command.add_argument_group("仅限 pipeline，时间单位为仿真秒")
        stream.add_argument("--speed-profile", choices=[f"V{i}" for i in range(1, 8)], help="默认 V3")
        stream.add_argument("--disturbance", choices=[f"D{i}" for i in range(4)], help="入场扰动，默认 D0")
        command.add_argument("--seed", type=int, help="首轮种子，连续分拣默认 0")
        stream.add_argument("--load", type=float, help="起始负载 0～1，默认 0.1")
        stream.add_argument("--load-end", type=float, help="终点负载 0～1，省略则恒定")
        stream.add_argument("--max-rate", type=float, help="满负载计划件数/min，默认 120")
        stream.add_argument("--pool-size", type=int, help="每种颜色的活动槽数，默认 12")
        stream.add_argument("--a-max", type=float, help="V7 加速度上限 m/s²，默认 0.5")
        stream.add_argument("--warmup", type=float, help="预热时长，默认 0")
        stream.add_argument("--duration", type=float, help="计量时长，默认 180")
        stream.add_argument("--drain", type=float, help="清场时限，默认 90")
        stream.add_argument("--transport-timeout", type=float, help="输送时限，默认 65")

    trace = commands.add_parser("trace", help="记录并回放分拣策略的每个控制步")
    trace.add_argument("--scene", choices=("factory", "static"), default="factory")
    trace.add_argument("--belt-speed", type=float, help="工厂传送带速度，单位 m/s")
    trace.add_argument("--policy", choices=POLICY_CHOICES, default="baseline")
    trace.add_argument("--compare-policy", choices=POLICY_CHOICES, help="用同一个初始状态跑第二种策略")
    trace.add_argument("--seed", type=int, default=0)
    trace.add_argument("--output", help="HTML 保存路径，默认输出到 results/")

    verify_parser = commands.add_parser("verify", help="验收工厂传送带")
    verify_parser.add_argument("--pipeline", action="store_true", help="检查三臂连续分拣的带速和物理接触")
    commands.add_parser("diagnose", help="诊断静态分拣策略")
    commands.add_parser("reachability", help="检查静态任务的候选位置可达性")
    commands.add_parser("check-env", help="检查仿真依赖和离屏渲染")
    args = parser.parse_args()

    if args.command in ("benchmark", "demo"):
        config = None
        cans_per_color = getattr(args, "cans_per_color", 1)
        options = {k: v for k, v in vars(args).items()
                   if k not in {"command", "scene", "policy", "episodes", "cycles", "belt_speed",
                                "no_viewer", "record", "seed", "cans_per_color"} and v is not None}
        legacy = args.command == "demo" and (
            args.cycles is not None or args.belt_speed is not None or cans_per_color != 1
        )
        if args.scene not in ("pipeline", "pipeline-mixed") and (
            options or (args.command == "benchmark" and args.seed is not None)
        ):
            parser.error("continuous feed options require --scene pipeline")
        if args.scene == "pipeline-mixed" and options:
            parser.error("continuous feed options require --scene pipeline")
        if legacy and options:
            parser.error("--cycles / --belt-speed cannot be combined with continuous feed options")
        streaming = args.scene == "pipeline" and (args.command == "benchmark" or not legacy)
        if streaming:
            if args.seed is not None:
                options["seed"] = args.seed
            from simulation.factory_config import FactoryConfig

            options.setdefault("speed_profile", "V3")
            try:
                config = FactoryConfig(**options)
            except (TypeError, ValueError) as exc:
                parser.error(str(exc))
            args.episodes = args.episodes or 1
            if config.seed + args.episodes > 2**32:
                parser.error("末轮种子超出 32 位无符号整数范围")
        else:
            args.episodes = args.episodes or 8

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
        from policies.pickplace import DirectTrackPolicy, PickPlacePolicy
        from policies.posture_pickplace import MixedPosturePolicy

        policy_factories = {
            "baseline": PickPlacePolicy,
            "baseline-pid": BaselinePIDPolicy,
            "direct-track": DirectTrackPolicy,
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

                run_benchmark(policy_factory, args.episodes, config=config)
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
                cans_per_color=args.cans_per_color, config=config,
            )
    elif args.command == "verify":
        from scripts.diagnostics import verify

        return verify(pipeline=args.pipeline)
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
