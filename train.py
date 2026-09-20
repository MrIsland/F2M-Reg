from config import parse_args


def main():
    args = parse_args()
    if args.cfg['type'] == 'sim':
        from matching_sim import Matching_Sim
        trainer = Matching_Sim(args.cfg)
    elif args.cfg['type'] == 'real':
        from matching_real import Matching_Real
        trainer = Matching_Real(args.cfg)
    else:
        raise ValueError('Training requires type sim or real')
    trainer.train()


if __name__ == '__main__':
    main()
