"""工厂分拣项目的演示、验收和诊断入口。"""

import argparse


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

    station = commands.add_parser("station", help="打开工厂工位场景（纯 MuJoCo，无机器人）")
    station.add_argument("--camera", default="overview",
                         help="起始机位: front / side / top / overview")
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
    elif args.command == "station":
        from scripts.station import view

        view(camera=args.camera)
    else:
        from scripts.diagnostics import check_env

        check_env()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
