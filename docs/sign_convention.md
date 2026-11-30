# 光流符号约定（实测结论）

判定方法：把整图 `mean(u)` 的符号映射成相机运动方向，与 BLINK MVR 的 GT（(A)=left / (B)=right）比对一致率。

| 约定 | 规则 | 与 GT 一致率 |
|---|---|---|
| 上游写法 | `left if mean_u < 0 else right` | 126/133 = 94.7% |
| 取反 | `right if mean_u < 0 else left` | 7/133 = 5.3% |

**结论：采用 `upstream`**

## 逐条明细

| idx | GT | mean_u | GT 方向 | 上游映射 | 取反映射 |
|---|---|---|---|---|---|
| val_Multi-view_Reasoning_1 | (B) | +107.4118 | right | right | left |
| val_Multi-view_Reasoning_2 | (A) | -116.2546 | left | left | right |
| val_Multi-view_Reasoning_3 | (A) | -73.7474 | left | left | right |
| val_Multi-view_Reasoning_4 | (A) | -102.7029 | left | left | right |
| val_Multi-view_Reasoning_5 | (B) | +112.9933 | right | right | left |
| val_Multi-view_Reasoning_6 | (B) | +125.2435 | right | right | left |
| val_Multi-view_Reasoning_7 | (B) | +163.9502 | right | right | left |
| val_Multi-view_Reasoning_8 | (B) | +266.7201 | right | right | left |
| val_Multi-view_Reasoning_9 | (B) | +61.9203 | right | right | left |
| val_Multi-view_Reasoning_10 | (B) | +136.3941 | right | right | left |
| val_Multi-view_Reasoning_11 | (A) | -201.3865 | left | left | right |
| val_Multi-view_Reasoning_12 | (B) | +16.8754 | right | right | left |
| val_Multi-view_Reasoning_13 | (A) | -102.2508 | left | left | right |
| val_Multi-view_Reasoning_14 | (A) | -47.6134 | left | left | right |
| val_Multi-view_Reasoning_15 | (B) | +177.6543 | right | right | left |
| val_Multi-view_Reasoning_16 | (A) | -1.4295 | left | left | right |
| val_Multi-view_Reasoning_17 | (A) | -97.7280 | left | left | right |
| val_Multi-view_Reasoning_18 | (B) | +166.8572 | right | right | left |
| val_Multi-view_Reasoning_19 | (B) | -3.6649 | right | left | right |
| val_Multi-view_Reasoning_20 | (B) | +73.5736 | right | right | left |
| val_Multi-view_Reasoning_21 | (A) | -191.9060 | left | left | right |
| val_Multi-view_Reasoning_22 | (A) | -216.4395 | left | left | right |
| val_Multi-view_Reasoning_23 | (B) | +91.0693 | right | right | left |
| val_Multi-view_Reasoning_24 | (A) | -452.6972 | left | left | right |
| val_Multi-view_Reasoning_25 | (B) | +49.7114 | right | right | left |
| val_Multi-view_Reasoning_26 | (B) | +62.7700 | right | right | left |
| val_Multi-view_Reasoning_27 | (B) | +180.4204 | right | right | left |
| val_Multi-view_Reasoning_28 | (A) | -116.6941 | left | left | right |
| val_Multi-view_Reasoning_29 | (B) | +116.2268 | right | right | left |
| val_Multi-view_Reasoning_30 | (A) | -150.3980 | left | left | right |
| val_Multi-view_Reasoning_31 | (A) | -64.8729 | left | left | right |
| val_Multi-view_Reasoning_32 | (B) | +223.2164 | right | right | left |
| val_Multi-view_Reasoning_33 | (A) | -87.3556 | left | left | right |
| val_Multi-view_Reasoning_34 | (B) | +181.4889 | right | right | left |
| val_Multi-view_Reasoning_35 | (B) | +226.2239 | right | right | left |
| val_Multi-view_Reasoning_36 | (B) | +58.7221 | right | right | left |
| val_Multi-view_Reasoning_37 | (B) | +284.5521 | right | right | left |
| val_Multi-view_Reasoning_38 | (B) | +106.6682 | right | right | left |
| val_Multi-view_Reasoning_39 | (A) | -177.3963 | left | left | right |
| val_Multi-view_Reasoning_40 | (A) | -516.1196 | left | left | right |
| val_Multi-view_Reasoning_41 | (A) | -306.6421 | left | left | right |
| val_Multi-view_Reasoning_42 | (B) | +203.4375 | right | right | left |
| val_Multi-view_Reasoning_43 | (A) | -121.1997 | left | left | right |
| val_Multi-view_Reasoning_44 | (B) | +110.4915 | right | right | left |
| val_Multi-view_Reasoning_45 | (A) | -84.6722 | left | left | right |
| val_Multi-view_Reasoning_46 | (A) | -267.1770 | left | left | right |
| val_Multi-view_Reasoning_47 | (A) | -120.7883 | left | left | right |
| val_Multi-view_Reasoning_48 | (B) | +224.0678 | right | right | left |
| val_Multi-view_Reasoning_49 | (A) | -133.8452 | left | left | right |
| val_Multi-view_Reasoning_50 | (B) | +159.0903 | right | right | left |
| val_Multi-view_Reasoning_51 | (B) | +404.3119 | right | right | left |
| val_Multi-view_Reasoning_52 | (B) | +79.8083 | right | right | left |
| val_Multi-view_Reasoning_53 | (A) | -83.4611 | left | left | right |
| val_Multi-view_Reasoning_54 | (B) | +213.6511 | right | right | left |
| val_Multi-view_Reasoning_55 | (B) | +82.9975 | right | right | left |
| val_Multi-view_Reasoning_56 | (A) | -194.0729 | left | left | right |
| val_Multi-view_Reasoning_57 | (B) | +42.9236 | right | right | left |
| val_Multi-view_Reasoning_58 | (A) | +3.7138 | left | right | left |
| val_Multi-view_Reasoning_59 | (B) | +343.7354 | right | right | left |
| val_Multi-view_Reasoning_60 | (B) | +269.6687 | right | right | left |
| val_Multi-view_Reasoning_61 | (B) | +223.5726 | right | right | left |
| val_Multi-view_Reasoning_62 | (B) | +328.5795 | right | right | left |
| val_Multi-view_Reasoning_63 | (B) | +82.1862 | right | right | left |
| val_Multi-view_Reasoning_64 | (B) | +174.7355 | right | right | left |
| val_Multi-view_Reasoning_65 | (A) | -9.1246 | left | left | right |
| val_Multi-view_Reasoning_66 | (A) | -23.4027 | left | left | right |
| val_Multi-view_Reasoning_67 | (B) | +37.5483 | right | right | left |
| val_Multi-view_Reasoning_68 | (B) | +38.6151 | right | right | left |
| val_Multi-view_Reasoning_69 | (A) | -190.7378 | left | left | right |
| val_Multi-view_Reasoning_70 | (B) | +21.8986 | right | right | left |
| val_Multi-view_Reasoning_71 | (B) | -133.9376 | right | left | right |
| val_Multi-view_Reasoning_72 | (A) | -41.5462 | left | left | right |
| val_Multi-view_Reasoning_73 | (B) | +45.6324 | right | right | left |
| val_Multi-view_Reasoning_74 | (B) | +103.6392 | right | right | left |
| val_Multi-view_Reasoning_75 | (B) | +2.3851 | right | right | left |
| val_Multi-view_Reasoning_76 | (A) | -247.1876 | left | left | right |
| val_Multi-view_Reasoning_77 | (A) | -309.1221 | left | left | right |
| val_Multi-view_Reasoning_78 | (A) | -123.0248 | left | left | right |
| val_Multi-view_Reasoning_79 | (B) | +254.6317 | right | right | left |
| val_Multi-view_Reasoning_80 | (B) | +124.1717 | right | right | left |
| val_Multi-view_Reasoning_81 | (B) | +106.8653 | right | right | left |
| val_Multi-view_Reasoning_82 | (B) | +96.9442 | right | right | left |
| val_Multi-view_Reasoning_83 | (B) | +47.6593 | right | right | left |
| val_Multi-view_Reasoning_84 | (B) | +499.0093 | right | right | left |
| val_Multi-view_Reasoning_85 | (A) | -225.8664 | left | left | right |
| val_Multi-view_Reasoning_86 | (A) | -100.7305 | left | left | right |
| val_Multi-view_Reasoning_87 | (A) | -172.4531 | left | left | right |
| val_Multi-view_Reasoning_88 | (A) | -29.3430 | left | left | right |
| val_Multi-view_Reasoning_89 | (A) | -125.8796 | left | left | right |
| val_Multi-view_Reasoning_90 | (A) | -173.8565 | left | left | right |
| val_Multi-view_Reasoning_91 | (B) | +138.4638 | right | right | left |
| val_Multi-view_Reasoning_92 | (A) | -48.4410 | left | left | right |
| val_Multi-view_Reasoning_93 | (B) | +137.5557 | right | right | left |
| val_Multi-view_Reasoning_94 | (B) | +6.7800 | right | right | left |
| val_Multi-view_Reasoning_95 | (B) | +42.6378 | right | right | left |
| val_Multi-view_Reasoning_96 | (A) | -198.0695 | left | left | right |
| val_Multi-view_Reasoning_97 | (A) | -280.1572 | left | left | right |
| val_Multi-view_Reasoning_98 | (B) | +150.1949 | right | right | left |
| val_Multi-view_Reasoning_99 | (A) | +16.1112 | left | right | left |
| val_Multi-view_Reasoning_100 | (A) | -102.3422 | left | left | right |
| val_Multi-view_Reasoning_101 | (B) | +206.4318 | right | right | left |
| val_Multi-view_Reasoning_102 | (B) | +83.6247 | right | right | left |
| val_Multi-view_Reasoning_103 | (A) | -58.7220 | left | left | right |
| val_Multi-view_Reasoning_104 | (A) | -61.1468 | left | left | right |
| val_Multi-view_Reasoning_105 | (A) | -33.9504 | left | left | right |
| val_Multi-view_Reasoning_106 | (B) | +110.8981 | right | right | left |
| val_Multi-view_Reasoning_107 | (A) | -124.7549 | left | left | right |
| val_Multi-view_Reasoning_108 | (A) | -120.4126 | left | left | right |
| val_Multi-view_Reasoning_109 | (A) | -196.7840 | left | left | right |
| val_Multi-view_Reasoning_110 | (B) | +168.2046 | right | right | left |
| val_Multi-view_Reasoning_111 | (A) | -12.6034 | left | left | right |
| val_Multi-view_Reasoning_112 | (A) | -91.0428 | left | left | right |
| val_Multi-view_Reasoning_113 | (B) | +178.6324 | right | right | left |
| val_Multi-view_Reasoning_114 | (A) | -68.2515 | left | left | right |
| val_Multi-view_Reasoning_115 | (B) | -0.9732 | right | left | right |
| val_Multi-view_Reasoning_116 | (A) | -33.5515 | left | left | right |
| val_Multi-view_Reasoning_117 | (B) | +401.5491 | right | right | left |
| val_Multi-view_Reasoning_118 | (B) | +125.3531 | right | right | left |
| val_Multi-view_Reasoning_119 | (B) | +504.9385 | right | right | left |
| val_Multi-view_Reasoning_120 | (B) | +180.1440 | right | right | left |
| val_Multi-view_Reasoning_121 | (B) | +59.0457 | right | right | left |
| val_Multi-view_Reasoning_122 | (B) | +52.8420 | right | right | left |
| val_Multi-view_Reasoning_123 | (A) | -151.5581 | left | left | right |
| val_Multi-view_Reasoning_124 | (B) | -36.2382 | right | left | right |
| val_Multi-view_Reasoning_125 | (B) | +52.6153 | right | right | left |
| val_Multi-view_Reasoning_126 | (B) | +98.3008 | right | right | left |
| val_Multi-view_Reasoning_127 | (A) | -27.0726 | left | left | right |
| val_Multi-view_Reasoning_128 | (B) | +153.3892 | right | right | left |
| val_Multi-view_Reasoning_129 | (A) | -48.6735 | left | left | right |
| val_Multi-view_Reasoning_130 | (A) | +14.2170 | left | right | left |
| val_Multi-view_Reasoning_131 | (B) | +178.0531 | right | right | left |
| val_Multi-view_Reasoning_132 | (B) | +147.3248 | right | right | left |
| val_Multi-view_Reasoning_133 | (A) | -488.7308 | left | left | right |
