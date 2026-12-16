# exp356-v4g (diagnostic, private)

exp356_clean v5 with one change: the dataset `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` is attached again.
The frozen pipeline then finds `casmi26-fpnet-full1/fpnet_full1.pt` (engine FP bank) instead of falling back to `fpnet_0`,
and reads the bundled copies of the v4b/v3/v2-pool assets. COMMIT_MODE is 'fast'.
Purpose: measure how much of the 0.418 -> 0.514 gap comes from the asset bundle. Not a final candidate until
fpnet-full1 build code is confirmed (see research/reverse_eng_1124/exp356_eligibility.md).
