#!/usr/bin/env python3
"""
表情包离线索引脚本
扫描 ChineseBQB 素材目录，用 Chinese-CLIP ViT-B-16 编码图片向量，存入 ChromaDB。
"""

import os
import sys
import argparse
import hashlib
import logging
from pathlib import Path
from PIL import Image

# 国内镜像
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
from cn_clip.clip import load_from_name as cn_clip_load, tokenize as cn_clip_tokenize
import chromadb

# ── 日志 ──────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("index")

# ── 常量 ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "ChineseBQB"
CHROMA_DIR = PROJECT_ROOT / "index" / "chroma_db"
COLLECTION_NAME = "sticker"
MODEL_NAME = "ViT-B-16"
MODEL_DOWNLOAD_ROOT = str(PROJECT_ROOT / "models")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
DEVICE = "cpu"


def make_id(filepath: Path) -> str:
    """根据文件绝对路径生成唯一 id"""
    return hashlib.md5(str(filepath).encode()).hexdigest()


def load_image(filepath: Path):
    """加载图片，GIF 只取第一帧，失败返回 None"""
    try:
        img = Image.open(filepath)
        if img.mode == "RGBA":
            img = img.convert("RGB")
        elif img.mode != "RGB":
            img = img.convert("RGB")
        return img
    except Exception as e:
        log.warning(f"无法加载图片 {filepath}: {e}")
        return None


def scan_images(data_dir: Path):
    """扫描目录下所有图片文件，返回 [(path, category), ...]"""
    images = []
    for category_dir in sorted(data_dir.iterdir()):
        if not category_dir.is_dir():
            continue
        category = category_dir.name
        for fp in sorted(category_dir.iterdir()):
            if fp.suffix.lower() in IMAGE_EXTENSIONS:
                images.append((fp, category))
    return images


def build_index(data_dir: Path, batch_size: int = 32, rebuild: bool = False):
    """构建索引主流程"""
    # 1. 扫描图片
    log.info(f"扫描素材目录: {data_dir}")
    images = scan_images(data_dir)
    log.info(f"共发现 {len(images)} 张图片")

    if not images:
        log.error("未找到图片，退出")
        return

    # 2. 加载模型
    log.info(f"加载 Chinese-CLIP 模型: {MODEL_NAME}")
    model, preprocess = cn_clip_load(MODEL_NAME, device=DEVICE, download_root=MODEL_DOWNLOAD_ROOT)
    model.eval()
    log.info("模型加载完成")

    # 3. 初始化 ChromaDB
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if rebuild:
        log.info("清空重建索引...")
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    existing_ids = set(collection.get(include=[])["ids"]) if not rebuild else set()
    log.info(f"已有索引 {len(existing_ids)} 条")

    # 4. 批量编码 & 入库
    batch_images = []
    batch_records = []
    indexed = 0
    skipped = 0
    failed = 0

    for i, (filepath, category) in enumerate(images):
        doc_id = make_id(filepath)

        # 断点续索引：跳过已存在的
        if doc_id in existing_ids:
            skipped += 1
            if (i + 1) % 100 == 0:
                log.info(f"进度: {i + 1}/{len(images)} (已索引 {indexed}, 跳过 {skipped}, 失败 {failed})")
            continue

        img = load_image(filepath)
        if img is None:
            failed += 1
            continue

        # 预处理图片
        try:
            tensor = preprocess(img).unsqueeze(0).to(DEVICE)
        except Exception as e:
            log.warning(f"预处理失败 {filepath}: {e}")
            failed += 1
            continue

        batch_images.append(tensor)
        batch_records.append({
            "id": doc_id,
            "path": str(filepath.resolve()),
            "category": category,
            "filename": filepath.name,
        })

        # 批量编码
        if len(batch_images) >= batch_size:
            _encode_and_store(model, collection, batch_images, batch_records)
            indexed += len(batch_records)
            batch_images.clear()
            batch_records.clear()
            log.info(f"进度: {i + 1}/{len(images)} (已索引 {indexed}, 跳过 {skipped}, 失败 {failed})")

    # 处理剩余
    if batch_images:
        _encode_and_store(model, collection, batch_images, batch_records)
        indexed += len(batch_records)

    log.info(f"索引完成！共索引 {indexed} 张，跳过 {skipped} 张，失败 {failed} 张")
    log.info(f"ChromaDB 总条目: {collection.count()}")


def _encode_and_store(model, collection, batch_tensors, batch_records):
    """编码一批图片向量并存入 ChromaDB"""
    with torch.no_grad():
        # stack 所有图片 tensor → [B, C, H, W]
        batch = torch.cat(batch_tensors, dim=0)
        features = model.encode_image(batch)
        # L2 normalize
        features = features / features.norm(dim=-1, keepdim=True)
        embeddings = features.cpu().tolist()

    ids = [r["id"] for r in batch_records]
    documents = [r["category"] for r in batch_records]
    metadatas = [
        {"path": r["path"], "category": r["category"], "filename": r["filename"]}
        for r in batch_records
    ]

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )


def main():
    parser = argparse.ArgumentParser(description="表情包离线索引脚本")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(DEFAULT_DATA_DIR),
        help=f"素材目录 (默认: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="编码批次大小 (默认: 32)",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="清空重建索引",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        log.error(f"素材目录不存在: {data_dir}")
        sys.exit(1)

    build_index(data_dir, batch_size=args.batch_size, rebuild=args.rebuild)


if __name__ == "__main__":
    main()
