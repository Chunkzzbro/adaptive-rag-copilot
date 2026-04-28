from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import pdfplumber
import structlog

log = structlog.get_logger()


@dataclass
class Document:
    content: str
    source: str
    page: int = 0
    metadata: dict = field(default_factory=dict)


class DocumentLoader:
    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}

    def load(self, path: str | Path) -> List[Document]:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if path.suffix not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {path.suffix}")

        if path.suffix == ".pdf":
            return self._load_pdf(path)
        return self._load_text(path)

    def load_directory(self, dir_path: str | Path) -> List[Document]:
        dir_path = Path(dir_path)
        documents: List[Document] = []
        for file in sorted(dir_path.iterdir()):
            if file.suffix in self.SUPPORTED_EXTENSIONS:
                log.info("loading_file", path=str(file))
                documents.extend(self.load(file))
        log.info("directory_loaded", total_documents=len(documents))
        return documents

    def _load_pdf(self, path: Path) -> List[Document]:
        documents = []
        with pdfplumber.open(path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                text = page.extract_text()
                if text and text.strip():
                    documents.append(Document(
                        content=text.strip(),
                        source=path.name,
                        page=page_num,
                    ))
        log.info("pdf_loaded", source=path.name, pages=len(documents))
        return documents

    def _load_text(self, path: Path) -> List[Document]:
        content = path.read_text(encoding="utf-8", errors="ignore").strip()
        log.info("text_loaded", source=path.name, chars=len(content))
        return [Document(content=content, source=path.name, page=0)]
