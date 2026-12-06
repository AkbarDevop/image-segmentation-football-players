import splitfolders

import config

def main():
    splitfolders.ratio(config.RAW_DIR, output=config.DATA_DIR, seed=config.RANDOM_SEED,
                        ratio=(0.7, 0.15, 0.15))


if __name__ == "__main__":
    main()