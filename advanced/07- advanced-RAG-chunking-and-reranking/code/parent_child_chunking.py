def create_parent_child_chunks(text, parent_size=200, child_size=50):
    words = text.split()
    parents = []
    children = []
    child_to_parent = {}

    parent_idx = 0
    start = 0
    while start < len(words):
        parent_end = min(start + parent_size, len(words))
        parent_text = " ".join(words[start:parent_end])
        parents.append(parent_text)

        child_start = start
        while child_start < parent_end:
            child_end = min(child_start + child_size, parent_end)
            child_text = " ".join(words[child_start:child_end])
            child_idx = len(children)
            children.append(child_text)
            child_to_parent[child_idx] = parent_idx
            child_start += child_size

        parent_idx += 1
        start += parent_size

    return parents, children, child_to_parent


def create_parent_child_chunks_per_document(documents, sources, parent_size=200, child_size=50):
    """Chunk each document on its own so no parent spans two documents.

    Returns parents, children, child_to_parent and parent_sources, where
    parent_sources[i] is the source name of parents[i].
    """
    parents, children, child_to_parent, parent_sources = [], [], {}, []
    for doc, source in zip(documents, sources):
        doc_parents, doc_children, doc_map = create_parent_child_chunks(
            doc, parent_size=parent_size, child_size=child_size
        )
        parent_offset, child_offset = len(parents), len(children)
        parents.extend(doc_parents)
        children.extend(doc_children)
        parent_sources.extend([source] * len(doc_parents))
        for child_idx, parent_idx in doc_map.items():
            child_to_parent[child_offset + child_idx] = parent_offset + parent_idx
    return parents, children, child_to_parent, parent_sources