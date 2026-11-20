from collections import Counter
from pathlib import Path
from unstructured.partition.pdf import partition_pdf
from unstructured.documents.elements import Title, NarrativeText, ListItem, Table, Image

# PDF Parsing
pdf_files = sorted(Path("Syllabus_for_Rag").glob("*.pdf"))
elments = []

for pdf_file in pdf_files:
    print(f"Parsing {pdf_file}")
    elments.extend(partition_pdf(
        filename=str(pdf_file),
        strategy="hi_res",
        infer_table_structure=True,
        extract_images_in_pdf = True,
        languages = ["en"],
        extract_image_block_output_dir = "./data/images"
    ))

print("Document Elements")
counts = Counter(el.category for el in elments)
print(counts)

text_elements = [e for e in elments if isinstance(e, NarrativeText)]
print(len(text_elements))
print(text_elements)

for e in text_elements[:20]:
    print(e.text)
    print("\n")

image_elements = [e for e in elments if isinstance(e, Image)]
print(len(image_elements))

for image in image_elements[:20]:
    print(image.metadata.image_path)
    print("\n")

text_and_image_elements = [e for e in elments if isinstance(e, (NarrativeText, Image))]

for e in text_and_image_elements:
    if isinstance(e, NarrativeText):
        print(e.text)
    elif isinstance(e, Image):
        print(e.metadata.image_path)

# Pip Commands for installation
# pip install "unstructured[pdf,image]"
# pip install tesseract
