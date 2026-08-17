# 表情包搜索项目环境信息

## Python 环境
- 路径：~/.venv/sticker-search/
- 版本：Python 3.11.15

## 关键依赖
| 包 | 版本 |
|----|------|
| torch | 2.13.0 |
| torchvision | 0.28.0 |
| transformers | 5.15.0 |
| chromadb | 1.5.9 |
| open_clip_torch | 3.3.0 |
| cn_clip | 1.6.0 |
| Pillow | 12.3.0 |
| sentence-transformers | 5.7.0 |

## 模型
- 名称：Chinese-CLIP ViT-B-16
- 加载方式：cn_clip.clip.load_from_name('ViT-B-16', device='cpu')
- 向量维度：512
- 模型下载目录：~/Projects/sticker-search/models/
- 国内镜像：HF_ENDPOINT=https://hf-mirror.com

## 注意事项
- Chinese-CLIP 官方用 cn_clip 包加载，不支持 open_clip 的 hf-hub 格式
- open_clip_torch 已安装但 Chinese-CLIP 不走它，后续如需其他 CLIP 模型可用
