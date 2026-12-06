import splitfolders

splitfolders.ratio("data", output="data_split",
                   seed=1337, ratio=(.7, .15, .15), group_prefix=None, group=None)