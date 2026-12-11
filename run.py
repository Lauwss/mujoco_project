"""工厂分拣项目的演示、验收和诊断入口。"""

import argparse
import sys


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("回合数必须大于零")
    return result


def main():
    parser = argparse.ArgumentParser(description="运行分拣演示、验收或诊断")
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo", help="运行分拣演示")
    demo.add_argument("--scene", choices=("factory", "static"), default="factory")
    demo.add_argument("--episodes", type=positive_int, default=1)
    demo.add_argument("--belt-speed", type=float, default=None, help="工厂传送带速度，单位 m/s")
    demo.add_argument("--no-viewer", action="store_true", help="无窗口运行")
    demo.add_argument("--record", action="store_true", help="录制最后一回合")

    commands.add_parser("verify", help="验收工厂传送带")
    commands.add_parser("diagnose", help="诊断静态分拣策略")
    commands.add_parser("reachability", help="检查静态任务的候选位置可达性")
    commands.add_parser("check-env", help="检查仿真依赖和离屏渲染")

    tri = commands.add_parser("tri", help="三臂分拣线")
    tri.add_argument("--episodes", type=positive_int, default=1)
    tri.add_argument("--belt-speed", type=float, default=0.03)
    tri.add_argument("--camera-size", type=int, default=240)
    commands.add_parser("tri-ui", help="打开三臂分拣线图形界面")
    commands.add_parser("tri-cameras", help="渲染三路工位相机画面")
    commands.add_parser("tri-perception", help="检查 top 相机 + 模板匹配精度")

    collect = commands.add_parser("nn-collect", help="采集神经网络数据集")
    collect.add_argument("--episodes", type=positive_int, default=8)
    collect.add_argument("--noise", type=float, default=0.004)

    train = commands.add_parser("nn-train", help="训练行为克隆策略")
    train.add_argument("--epochs", type=int, default=80)

    play = commands.add_parser("nn-run", help="用策略网络直接控制三条机械臂")
    play.add_argument("--episodes", type=positive_int, default=1)
    play.add_argument("--max-steps", type=int, default=300)
    play.add_argument("--perception", action="store_true", help="用相机识别结果而不是真值")
    args = parser.parse_args()

    if args.command == "demo":
        if args.scene == "static" and args.belt_speed is not None:
            parser.error("--belt-speed 只适用于工厂场景")
        from scripts.demo import run_demo

        run_demo(
            args.scene, args.episodes, viewer=not args.no_viewer,
            record=args.record, belt_speed=args.belt_speed,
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
    elif args.command == "tri":
        from scripts import test_tri_line

        argv = ["prog", "--episodes", str(args.episodes),
                "--belt-speed", str(args.belt_speed)]
        old = sys.argv
        sys.argv = argv
        try:
            return test_tri_line.main()
        finally:
            sys.argv = old
    elif args.command == "tri-ui":
        from ui import main as ui_main

        sys.argv = ["ui.py"]
        ui_main()
        return 0
    elif args.command == "tri-cameras":
        from scripts.render_cameras import main as render_main

        render_main()
        return 0
    elif args.command == "tri-perception":
        from scripts.check_perception import main as check_perception

        return check_perception()
    elif args.command == "nn-collect":
        from scripts.collect_dataset import main as collect_main

        sys.argv = ["collect_dataset.py", "--episodes", str(args.episodes),
                    "--noise", str(args.noise)]
        collect_main()
        return 0
    elif args.command == "nn-train":
        from scripts.train_bc import main as train_main

        sys.argv = ["train_bc.py", "--epochs", str(args.epochs)]
        train_main()
        return 0
    elif args.command == "nn-run":
        from scripts.run_nn_policy import main as play_main

        sys.argv = ["run_nn_policy.py", "--episodes", str(args.episodes),
                    "--max-steps", str(args.max_steps)]
        if args.perception:
            sys.argv.append("--perception")
        play_main()
        return 0
    else:
        from scripts.diagnostics import check_env

        check_env()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
