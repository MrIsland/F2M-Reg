from config import parse_args


def main():
    args = parse_args()
    from test import test
    from utils.common import setup_seed
    setup_seed(seed=1001)
    evaluator = test(args.cfg, split='test')
    evaluator.test()


if __name__ == '__main__':
    main()
