# Карта підходів

| Робота | Задача | Вхід → вихід | Метод | Код | Використано в проєкті |
|---|---|---|---|---|---|
| COLMAP (Schönberger, Frahm, CVPR 2016) | Structure-from-Motion | фото → пози камер, розріджені 3D-точки | пошук ознак, зіставлення, bundle adjustment | https://github.com/colmap/colmap | так, класичний baseline |
| VGGT (Wang et al., CVPR 2025), [arXiv 2503.11651](https://arxiv.org/abs/2503.11651) | feed-forward 3D | N фото → пози, глибина, точки за один прохід | трансформер 1 млрд параметрів | https://github.com/facebookresearch/vggt | так |
| Depth Anything 3 (2025), [arXiv 2511.10647](https://arxiv.org/abs/2511.10647) | multi-view depth + пози | N фото → глибина, пози | трансформер, версії 0.08–1.4 млрд | https://github.com/ByteDance-Seed/depth-anything-3 | так, DA3-Small |
| Fast3R (Yang et al., CVPR 2025), [arXiv 2501.13928](https://arxiv.org/abs/2501.13928) | feed-forward 3D | до 1000+ фото → точки за один прохід | багатовидове розширення DUSt3R | https://github.com/facebookresearch/fast3r | ні, лише огляд |
| MapAnything (2025), [arXiv 2509.13414](https://arxiv.org/abs/2509.13414) | метрична 3D-реконструкція | фото (+ опційно сенсори) → 3D у метрах | трансформер | https://github.com/facebookresearch/map-anything | ні, лише огляд |
| MASt3R-SLAM (CVPR 2025), [arXiv 2412.12392](https://arxiv.org/abs/2412.12392) | dense SLAM | відео → пози і щільна карта онлайн | MASt3R-пріор + SLAM | https://github.com/rmurai0610/MASt3R-SLAM | ні: автори тестували на RTX 4090 (24 ГБ) |
| SLAM3R (CVPR 2025), [arXiv 2412.09401](https://arxiv.org/abs/2412.09401) | dense SLAM | відео → щільна 3D-сцена, 20+ FPS | ковзне вікно + реєстрація фрагментів | https://github.com/PKU-VCL-3DV/SLAM3R | ні, лише огляд |
| 3D Gaussian Splatting (Kerbl et al., SIGGRAPH 2023), [arXiv 2308.04079](https://arxiv.org/abs/2308.04079) | представлення сцени | фото + пози → гаусіани для рендерингу | диференційований растеризатор | https://github.com/graphdeco-inria/gaussian-splatting | ні: дає рендер, а не стіни |
| RoomFormer (Yue et al., CVPR 2023), [arXiv 2211.15658](https://arxiv.org/abs/2211.15658) | floor plan з point cloud | карта густини зверху → багатокутники кімнат | трансформер, двоярусні запити | https://github.com/ywyue/RoomFormer | ні: старі залежності (torch 1.9, CUDA 11.1) |
| ARKitScenes (Baruch et al., NeurIPS 2021), [arXiv 2111.08897](https://arxiv.org/abs/2111.08897) | датасет | відео iPad + лазерні скани квартир | — | https://github.com/apple/ARKitScenes | так, дані й правильні відповіді |
| BIMScript, [arXiv 2608.21447](https://arxiv.org/abs/2608.21447) | структурована модель будівлі | сцена → програма-опис (геометрія, матеріали) | авторегресійна генерація | — | ні; знайдено, повний текст не опрацьовано |
| GeoRecon | — | — | — | — | роботи з такою назвою не знайдено, назва в завданні, ймовірно, неточна |

## Головні висновки огляду

1. Класичний SfM (COLMAP) потребує багато кадрів з великим перекриттям і текстури. Квартири з білими стінами для нього складні.
2. Feed-forward моделі (VGGT, DA3, Fast3R, MapAnything) видають 3D за один прохід без оптимізації. Вони набагато стійкіші до малої кількості кадрів, але пам'ять росте з кількістю кадрів.
3. Dense SLAM (MASt3R-SLAM, SLAM3R) працює онлайн, але потребує потужного GPU.
4. Gaussian Splatting — це спосіб показу сцени, а не структурований план.
5. Структурований план (RoomFormer) — окрема задача поверх 3D. У проєкті замість RoomFormer використано власний простіший метод (`manhattan`).
