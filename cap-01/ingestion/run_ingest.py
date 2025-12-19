"""Command-line script to run ingestion and write chunks as JSONL."""
import argparse
import json
from pathlib import Path
from ingestion.loader import find_files, load_file, chunk_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--chunk_size", type=int, default=1000)
    parser.add_argument("--overlap", type=int, default=200)
    args = parser.parse_args()

    files = find_files(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "chunks.jsonl"

    chunk_counter = 0
    with out_path.open("w", encoding="utf-8") as fw:
        for f in files:
            doc = load_file(str(f))
            if f.suffix.lower() == ".pdf" and "pages" in doc:
                for idx, page in enumerate(doc["pages"]):
                    page_number = page["page_number"]
                    page_text = page["text"]
                    lines = page_text.splitlines()
                    # Remove last two non-empty lines
                    nonempty_lines = [line for line in lines if line.strip()]
                    # Print first and last non-empty line for first page for debugging
                    #if idx < 1:
                        # print("##Page " + page_text)
                        # if len(nonempty_lines) > 0:
                        #     print(f"First non-empty line: {repr(nonempty_lines[0])}")
                        # if len(nonempty_lines) > 1:
                        #     print(f"Second non-empty line: {repr(nonempty_lines[1])}")
                        # if len(nonempty_lines) > 2:
                        #     print(f"Second last non-empty line: {repr(nonempty_lines[-2])}")
                        # if len(nonempty_lines) > 0:
                        #     print(f"Last non-empty line: {repr(nonempty_lines[-1])}")
                        
                    # Remove headers/footers (example: lines with page numbers or repeated patterns)
                    if len(nonempty_lines) > 2:
                        page_text_clean = "\n".join(nonempty_lines[:-2])
                    else:
                        page_text_clean = "\n".join(nonempty_lines)
                    chunks = chunk_text(page_text_clean, chunk_size=args.chunk_size, overlap=args.overlap)
                    for c in chunks:
                        item = {
                            "doc_id": f.stem,
                            "chunk_id": chunk_counter,
                            "chunk_length": len(c),
                            "source": str(f),
                            "page": page_number,
                            "page_content": c,
                        }
                        fw.write(json.dumps(item, ensure_ascii=False) + "\n")
                        chunk_counter += 1
            else:
                chunks = chunk_text(doc["text"], chunk_size=args.chunk_size, overlap=args.overlap)
                for c in chunks:
                    item = {
                        "doc_id": f.stem,
                        "chunk_id": chunk_counter,
                        "chunk_length": len(c),
                        "source": str(f),
                        "page": None,
                        "page_content": c,
                    }
                    fw.write(json.dumps(item, ensure_ascii=False) + "\n")
                    chunk_counter += 1

    print(f"Wrote chunks to {out_path}")


if __name__ == "__main__":
    main()
