"""
Synthetic Dataset Generator - Creates 55,000+ text files
Run: python utils/generate_dataset.py
"""

import os
import random
from pathlib import Path

random.seed(42)

TOPICS = {
    'technology': [
        'artificial intelligence machine learning deep learning neural networks',
        'python programming software development algorithms data structures',
        'cloud computing distributed systems microservices kubernetes docker',
        'cybersecurity encryption blockchain cryptocurrency bitcoin',
        'database sql nosql mongodb postgresql indexing query optimization',
        'web development javascript react nodejs frontend backend api rest',
        'computer vision image recognition object detection tensorflow pytorch',
        'natural language processing text mining sentiment analysis nlp',
        'operating systems linux windows unix kernel memory management',
        'network protocols tcp ip http https dns routing firewall',
    ],
    'science': [
        'quantum mechanics physics relativity energy mass momentum',
        'biology genetics dna rna protein evolution natural selection',
        'chemistry elements periodic table reactions molecules atoms',
        'astronomy planets stars galaxies universe cosmology telescope',
        'mathematics calculus algebra geometry statistics probability',
        'neuroscience brain neurons synapses cognition consciousness',
        'climate change global warming greenhouse gases carbon emissions',
        'ecology ecosystem biodiversity species habitat conservation',
        'medicine vaccine antibiotics disease treatment diagnosis',
        'psychology behavior cognition emotion motivation learning',
    ],
    'history': [
        'world war two allied axis powers europe pacific theater',
        'ancient rome empire julius caesar augustus republic senate',
        'industrial revolution steam engine factory labor working class',
        'french revolution liberty equality fraternity napoleon monarchy',
        'silk road trade china india persia europe merchants caravans',
        'colonial america independence revolution declaration constitution',
        'renaissance art painting sculpture florence italy humanism',
        'mughal empire india akbar shah jahan architecture culture',
        'pakistan history independence partition 1947 lahore karachi',
        'punjab university education lahore campus students faculty',
    ],
    'sports': [
        'cricket pakistan india test match world cup batting bowling',
        'football soccer premier league champions league goals striker',
        'basketball nba lakers bulls championship playoff finals',
        'tennis wimbledon grand slam federer nadal djokovic serena',
        'olympics games gold silver bronze medal athletes competition',
        'baseball mlb pitcher batter home run innings championship',
        'hockey ice rink puck goal goalkeeper penalty shootout',
        'athletics running marathon sprint field events world record',
    ],
    'literature': [
        'shakespeare hamlet romeo juliet macbeth sonnets poetry drama',
        'novel fiction author character plot setting narrative theme',
        'poetry verse meter rhyme stanza metaphor simile imagery',
        'urdu poetry allama iqbal faiz ahmed faiz ghazal shayari',
        'short story narrative fiction plot character dialogue setting',
        'classical literature greek mythology odyssey iliad homer',
        'modern fiction magical realism gabriel garcia marquez',
        'detective mystery sherlock holmes agatha christie thriller',
    ],
}

SENTENCE_TEMPLATES = [
    "The {noun} is an important aspect of {topic} that researchers study.",
    "Many scientists believe that {noun} plays a crucial role in {topic}.",
    "Studies have shown that {noun} and {topic} are closely related.",
    "The development of {noun} has significantly impacted the field of {topic}.",
    "Experts in {topic} often discuss the implications of {noun}.",
    "Recent advances in {noun} have transformed our understanding of {topic}.",
    "The relationship between {noun} and {topic} is complex and multifaceted.",
    "Understanding {noun} requires deep knowledge of {topic}.",
    "In the context of {topic}, {noun} serves several important functions.",
    "The history of {noun} is intertwined with the evolution of {topic}.",
    "Modern approaches to {topic} rely heavily on {noun}.",
    "Research in {noun} has opened new possibilities in {topic}.",
    "The impact of {noun} on {topic} cannot be overstated.",
    "Scholars debate the significance of {noun} within {topic}.",
    "New discoveries about {noun} continue to reshape {topic}.",
]

EXTRA_WORDS = [
    'important', 'significant', 'crucial', 'essential', 'fundamental',
    'advanced', 'modern', 'traditional', 'innovative', 'comprehensive',
    'detailed', 'systematic', 'theoretical', 'practical', 'experimental',
    'analysis', 'method', 'approach', 'framework', 'system', 'process',
    'results', 'findings', 'evidence', 'data', 'research', 'study',
    'application', 'implementation', 'evaluation', 'assessment', 'review',
]


def generate_document(topic_name, keywords, doc_num):
    keyword_list = keywords.split()
    lines = []
    main_kw = random.choice(keyword_list)
    secondary_kw = random.choice(keyword_list)
    lines.append(f"Title: {main_kw.title()} and {secondary_kw.title()} in {topic_name.title()}")
    lines.append(f"Document ID: {doc_num}")
    lines.append("")
    lines.append("Abstract:")
    for _ in range(random.randint(3, 6)):
        tmpl = random.choice(SENTENCE_TEMPLATES)
        lines.append(tmpl.format(noun=random.choice(keyword_list),
                                 topic=random.choice(keyword_list + [topic_name])))
    lines.append("")
    for para_num in range(random.randint(3, 8)):
        lines.append(f"Section {para_num + 1}:")
        for _ in range(random.randint(5, 15)):
            tmpl = random.choice(SENTENCE_TEMPLATES)
            lines.append(tmpl.format(noun=random.choice(keyword_list + EXTRA_WORDS),
                                     topic=random.choice(keyword_list + [topic_name] + EXTRA_WORDS)))
        context = random.sample(keyword_list + EXTRA_WORDS,
                                min(8, len(keyword_list + EXTRA_WORDS)))
        lines.append("Keywords: " + ", ".join(context))
        lines.append("")
    lines.append("Conclusion:")
    for _ in range(random.randint(2, 5)):
        tmpl = random.choice(SENTENCE_TEMPLATES)
        lines.append(tmpl.format(noun=random.choice(keyword_list), topic=topic_name))
    lines.append("")
    return "\n".join(lines)


def generate_dataset(output_dir: str, num_files: int = 55000):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    topic_list = list(TOPICS.items())
    files_per_topic = num_files // len(topic_list)
    extra = num_files % len(topic_list)
    total_created = 0
    print(f"Generating {num_files} documents in {output_dir}...")
    for i, (topic_name, keyword_sets) in enumerate(topic_list):
        topic_dir = output_dir / topic_name
        topic_dir.mkdir(exist_ok=True)
        count = files_per_topic + (1 if i < extra else 0)
        for j in range(count):
            doc_id = total_created
            keywords = random.choice(keyword_sets)
            content = generate_document(topic_name, keywords, doc_id)
            subdir = topic_dir / f"batch_{j // 1000:04d}"
            subdir.mkdir(exist_ok=True)
            fpath = subdir / f"doc_{doc_id:06d}.txt"
            with open(fpath, 'w', encoding='utf-8') as f:
                f.write(content)
            total_created += 1
            if total_created % 5000 == 0:
                print(f"  Created {total_created}/{num_files} files...")
    print(f"Done! {total_created} files created in {output_dir}")
    return str(output_dir)


if __name__ == "__main__":
    generate_dataset("data/corpus", num_files=55000)
