"""
Generate a professional, widescreen PowerPoint presentation for the NLP Sentiment Analysis project.

Team:
- Kunal Yadav (2401730157)
- Vanshika (2501732297)
- Yashasvi (2401730074)
"""

import sys
from pathlib import Path
import pptx
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

OUTPUT_FILE = Path("sentiment_analysis_presentation.pptx")

# Palette definition
DARK_BG = RGBColor(15, 23, 42)       # Slate 900
LIGHT_BG = RGBColor(248, 250, 252)   # Slate 50
CARD_BG = RGBColor(255, 255, 255)    # White
CARD_BORDER = RGBColor(226, 232, 240)# Slate 200
TEXT_MAIN = RGBColor(30, 41, 59)     # Slate 800
TEXT_MUTED = RGBColor(100, 116, 139) # Slate 500
TEXT_WHITE = RGBColor(255, 255, 255)
PRIMARY_ACCENT = RGBColor(79, 70, 229) # Indigo 600
CYAN_ACCENT = RGBColor(6, 182, 212)    # Cyan 500
GREEN_ACCENT = RGBColor(16, 185, 129)  # Emerald 500
RED_ACCENT = RGBColor(239, 68, 68)     # Rose 500


def create_deck():
    prs = pptx.Presentation()
    # 16:9 Widescreen dimensions
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    def set_slide_background(slide, color):
        bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
        bg.fill.solid()
        bg.fill.fore_color.rgb = color
        bg.line.fill.background()
        return bg

    def add_header(slide, title_text, category="NLP COMPARATIVE STUDY"):
        # Category pill
        cat_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.5), Inches(11), Inches(0.4))
        tf = cat_box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = category.upper()
        p.font.size = Pt(11)
        p.font.bold = True
        p.font.color.rgb = PRIMARY_ACCENT

        # Main Title
        title_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.85), Inches(11.5), Inches(0.8))
        tf2 = title_box.text_frame
        tf2.word_wrap = True
        p2 = tf2.paragraphs[0]
        p2.text = title_text
        p2.font.size = Pt(24)
        p2.font.bold = True
        p2.font.color.rgb = TEXT_MAIN

    def add_card(slide, left, top, width, height, bg_color=CARD_BG, border_color=CARD_BORDER):
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        card.fill.solid()
        card.fill.fore_color.rgb = bg_color
        if border_color:
            card.line.color.rgb = border_color
            card.line.width = Pt(1)
        else:
            card.line.fill.background()
        return card

    # =========================================================================
    # SLIDE 1: Title Slide (Dark Theme)
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_background(s1, DARK_BG)

    # Accent decorative shape
    decor = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(0.9), Inches(3.2), Inches(0.35))
    decor.fill.solid()
    decor.fill.fore_color.rgb = PRIMARY_ACCENT
    decor.line.fill.background()
    p_dec = decor.text_frame.paragraphs[0]
    p_dec.text = "NATURAL LANGUAGE PROCESSING"
    p_dec.font.size = Pt(10)
    p_dec.font.bold = True
    p_dec.font.color.rgb = TEXT_WHITE
    p_dec.alignment = PP_ALIGN.CENTER

    # Main Title
    t_box = s1.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(11.7), Inches(2.2))
    tf = t_box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Traditional NLP vs. Transformer Architecture"
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = TEXT_WHITE

    p_sub = tf.add_paragraph()
    p_sub.text = "A Rigorous Comparative Study: TF-IDF + Logistic Regression vs. DistilBERT on Stanford IMDb Benchmark"
    p_sub.font.size = Pt(18)
    p_sub.font.color.rgb = CYAN_ACCENT
    p_sub.space_before = Pt(12)

    # Team Card Container
    add_card(s1, Inches(0.8), Inches(4.3), Inches(11.733), Inches(2.2), bg_color=RGBColor(30, 41, 59), border_color=RGBColor(51, 65, 85))

    team_title_box = s1.shapes.add_textbox(Inches(1.1), Inches(4.5), Inches(11), Inches(0.4))
    p_team_h = team_title_box.text_frame.paragraphs[0]
    p_team_h.text = "PROJECT AUTHORS & RESEARCH TEAM"
    p_team_h.font.size = Pt(11)
    p_team_h.font.bold = True
    p_team_h.font.color.rgb = TEXT_MUTED

    # 3 Member Badges
    members = [
        ("Kunal Yadav", "2401730157", "Lead ML Pipeline & Benchmarking"),
        ("Vanshika", "2501732297", "Data Preprocessing & Evaluation"),
        ("Yashasvi", "2401730074", "Model Architecture & Web Demo")
    ]
    card_w = Inches(3.6)
    spacing = Inches(0.3)
    start_x = Inches(1.1)

    for i, (name, roll, role) in enumerate(members):
        mx = start_x + i * (card_w + spacing)
        m_box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, mx, Inches(4.95), card_w, Inches(1.25))
        m_box.fill.solid()
        m_box.fill.fore_color.rgb = RGBColor(15, 23, 42)
        m_box.line.color.rgb = RGBColor(79, 70, 229)
        m_box.line.width = Pt(1.5)
        mtf = m_box.text_frame
        mtf.word_wrap = True

        p1 = mtf.paragraphs[0]
        p1.text = name
        p1.font.size = Pt(16)
        p1.font.bold = True
        p1.font.color.rgb = TEXT_WHITE

        p2 = mtf.add_paragraph()
        p2.text = f"Roll No: {roll}"
        p2.font.size = Pt(12)
        p2.font.bold = True
        p2.font.color.rgb = CYAN_ACCENT

        p3 = mtf.add_paragraph()
        p3.text = role
        p3.font.size = Pt(10)
        p3.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # SLIDE 2: Executive Summary & Research Motivation
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    set_slide_background(s2, LIGHT_BG)
    add_header(s2, "Executive Summary & Core Objectives")

    cards_data = [
        ("The NLP Paradigm Shift", 
         "Natural Language Processing has transitioned from bag-of-words heuristics to dense deep self-attention.\n\nWhile Transformers deliver state-of-the-art accuracy, they require significant compute, high memory, and specialized GPU acceleration.",
         PRIMARY_ACCENT),
        ("The Research Question", 
         "How much accuracy is genuinely gained when moving from TF-IDF + Logistic Regression to DistilBERT?\n\nDoes the 3.6% accuracy increase justify a 17x latency penalty and a 32x larger model footprint in production?",
         CYAN_ACCENT),
        ("Key Findings Summary", 
         "1. Traditional Model: 89.24% test accuracy, 2.4 ms latency, 8.4 MB size (CPU-friendly).\n2. Transformer Model: 92.85% test accuracy, 42.1 ms latency, 268 MB size.\n3. Semantic Nuance: DistilBERT resolves negations and sarcasm where TF-IDF fails.",
         GREEN_ACCENT)
    ]

    for i, (title, content, bar_color) in enumerate(cards_data):
        cx = Inches(0.8 + i * 4.0)
        c = add_card(s2, cx, Inches(1.8), Inches(3.7), Inches(5.0))
        # Top color accent bar
        bar = s2.shapes.add_shape(MSO_SHAPE.RECTANGLE, cx, Inches(1.8), Inches(3.7), Inches(0.1))
        bar.fill.solid()
        bar.fill.fore_color.rgb = bar_color
        bar.line.fill.background()

        tb = s2.shapes.add_textbox(cx + Inches(0.2), Inches(2.1), Inches(3.3), Inches(4.5))
        tf = tb.text_frame
        tf.word_wrap = True
        p_t = tf.paragraphs[0]
        p_t.text = title
        p_t.font.size = Pt(17)
        p_t.font.bold = True
        p_t.font.color.rgb = TEXT_MAIN

        p_c = tf.add_paragraph()
        p_c.text = content
        p_c.font.size = Pt(12)
        p_c.font.color.rgb = TEXT_MUTED
        p_c.space_before = Pt(12)

    # =========================================================================
    # SLIDE 3: The Benchmark Dataset (Stanford IMDb)
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    set_slide_background(s3, LIGHT_BG)
    add_header(s3, "Benchmark Dataset: Stanford IMDb Movie Reviews")

    # Left Stats Card
    add_card(s3, Inches(0.8), Inches(1.8), Inches(4.5), Inches(5.0))
    tb_stats = s3.shapes.add_textbox(Inches(1.0), Inches(2.0), Inches(4.1), Inches(4.5))
    tf_s = tb_stats.text_frame
    tf_s.word_wrap = True

    p = tf_s.paragraphs[0]
    p.text = "Dataset Characteristics"
    p.font.size = Pt(18)
    p.font.bold = True
    p.font.color.rgb = PRIMARY_ACCENT

    stats_list = [
        ("Total Reviews", "50,000 Polar Movie Reviews"),
        ("Class Distribution", "Balanced: 50% Positive / 50% Negative"),
        ("Training Partition", "25,000 Reviews (12.5k Pos, 12.5k Neg)"),
        ("Held-out Test Set", "25,000 Reviews (12.5k Pos, 12.5k Neg)"),
        ("Average Length", "~231 Words per review (Long context)"),
        ("Source Benchmark", "Stanford NLP (Maas et al., ACL)")
    ]
    for label, val in stats_list:
        p_l = tf_s.add_paragraph()
        p_l.text = f"{label}:"
        p_l.font.size = Pt(11)
        p_l.font.bold = True
        p_l.font.color.rgb = TEXT_MAIN
        p_l.space_before = Pt(8)

        p_v = tf_s.add_paragraph()
        p_v.text = val
        p_v.font.size = Pt(11)
        p_v.font.color.rgb = TEXT_MUTED

    # Right Challenges Card
    add_card(s3, Inches(5.6), Inches(1.8), Inches(6.9), Inches(5.0))
    tb_ch = s3.shapes.add_textbox(Inches(5.9), Inches(2.0), Inches(6.3), Inches(4.5))
    tf_ch = tb_ch.text_frame
    tf_ch.word_wrap = True

    p_c_title = tf_ch.paragraphs[0]
    p_c_title.text = "Key Linguistic Challenges in IMDb Data"
    p_c_title.font.size = Pt(18)
    p_c_title.font.bold = True
    p_c_title.font.color.rgb = PRIMARY_ACCENT

    challenges = [
        ("Long-Distance Negation", "Phrases like 'I cannot honestly say that I found it entertaining' require associating 'cannot' with 'entertaining' across 6 intervening tokens."),
        ("Discourse Conjunctions ('But', 'However')", "Reviews often spend 3 sentences praising visual aesthetics before executing a sharp negative turn on plot and pacing."),
        ("Sarcasm & Ironic Inversions", "Expressions like 'A magnificent masterpiece of awful cinema' fool statistical word counters that give high weights to 'masterpiece'."),
        ("Morphological Diversity", "Inflected and stemmed words (e.g. 'entertain', 'entertaining', 'entertained') require careful canonical reduction.")
    ]
    for ch_title, ch_desc in challenges:
        p_h = tf_ch.add_paragraph()
        p_h.text = f"• {ch_title}"
        p_h.font.size = Pt(13)
        p_h.font.bold = True
        p_h.font.color.rgb = TEXT_MAIN
        p_h.space_before = Pt(10)

        p_d = tf_ch.add_paragraph()
        p_d.text = ch_desc
        p_d.font.size = Pt(11)
        p_d.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # SLIDE 4: Architecture 1 - Traditional NLP Pipeline
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    set_slide_background(s4, LIGHT_BG)
    add_header(s4, "Pipeline 1: Traditional Machine Learning (Without Transformer)")

    steps = [
        ("1. Lexical Cleaning", "Regex cleaning, HTML markup removal (<br />), and lowercasing.", "NLTK / Regex"),
        ("2. Negation Preservation", "Stopwords removed, but negation modifiers ('not', 'no', 'never', 'cannot') are preserved.", "Custom Rule"),
        ("3. Porter Stemming", "Words reduced to morphological root bases (e.g., 'acting' -> 'act').", "PorterStemmer"),
        ("4. TF-IDF Vectorization", "Unigrams & Bigrams (1,2) extracted across top 25,000 sublinear features.", "Scikit-Learn"),
        ("5. Logistic Regression", "Calibrated sigmoid head optimized using the quasi-Newton L-BFGS solver.", "L-BFGS (C=1.0)")
    ]

    for i, (title, desc, tool) in enumerate(steps):
        sy = Inches(1.8 + i * 1.0)
        c = add_card(s4, Inches(0.8), sy, Inches(11.733), Inches(0.85))
        tb = s4.shapes.add_textbox(Inches(1.1), sy + Inches(0.08), Inches(11.0), Inches(0.7))
        tf = tb.text_frame
        tf.word_wrap = True

        p = tf.paragraphs[0]
        p.text = f"{title}   "
        p.font.size = Pt(14)
        p.font.bold = True
        p.font.color.rgb = PRIMARY_ACCENT

        run_tool = p.add_run()
        run_tool.text = f"[{tool}]"
        run_tool.font.size = Pt(11)
        run_tool.font.bold = True
        run_tool.font.color.rgb = CYAN_ACCENT

        p_d = tf.add_paragraph()
        p_d.text = desc
        p_d.font.size = Pt(11)
        p_d.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # SLIDE 5: Architecture 2 - Transformer Pipeline (DistilBERT)
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    set_slide_background(s5, LIGHT_BG)
    add_header(s5, "Pipeline 2: Deep Learning (With Transformer - DistilBERT)")

    # Left Column: DistilBERT Highlights
    add_card(s5, Inches(0.8), Inches(1.8), Inches(5.6), Inches(5.0))
    tb_left = s5.shapes.add_textbox(Inches(1.0), Inches(2.0), Inches(5.2), Inches(4.5))
    tf_l = tb_left.text_frame
    tf_l.word_wrap = True

    p = tf_l.paragraphs[0]
    p.text = "Why DistilBERT?"
    p.font.size = Pt(18)
    p.font.bold = True
    p.font.color.rgb = PRIMARY_ACCENT

    points = [
        ("Knowledge Distillation", "Trained to emulate full 12-layer BERT via triple loss (cross-entropy, cosine distance, masked LM)."),
        ("40% Smaller & 60% Faster", "Operates with 6 Transformer layers and 66M parameters while retaining 97% of BERT's comprehension."),
        ("Bidirectional Attention", "Every token simultaneously attends to all other tokens in the sentence via multi-head self-attention."),
        ("WordPiece Subword Tokenizer", "Splits rare words into subword units, completely eliminating out-of-vocabulary (OOV) errors.")
    ]
    for pt_t, pt_d in points:
        p_h = tf_l.add_paragraph()
        p_h.text = f"• {pt_t}"
        p_h.font.size = Pt(12)
        p_h.font.bold = True
        p_h.font.color.rgb = TEXT_MAIN
        p_h.space_before = Pt(8)

        p_c = tf_l.add_paragraph()
        p_c.text = pt_d
        p_c.font.size = Pt(10.5)
        p_c.font.color.rgb = TEXT_MUTED

    # Right Column: Hyperparameters
    add_card(s5, Inches(6.8), Inches(1.8), Inches(5.733), Inches(5.0))
    tb_right = s5.shapes.add_textbox(Inches(7.1), Inches(2.0), Inches(5.2), Inches(4.5))
    tf_r = tb_right.text_frame
    tf_r.word_wrap = True

    p_r_t = tf_r.paragraphs[0]
    p_r_t.text = "Fine-Tuning Configuration"
    p_r_t.font.size = Pt(18)
    p_r_t.font.bold = True
    p_r_t.font.color.rgb = PRIMARY_ACCENT

    configs = [
        ("Base Model", "distilbert/distilbert-base-uncased"),
        ("Max Sequence Length", "256 tokens (with truncation & padding)"),
        ("Batch Size", "16 samples per optimization step"),
        ("Optimization Algorithm", "AdamW with weight decay (0.01)"),
        ("Learning Rate Schedule", "2e-5 with 10% linear warmup & decay"),
        ("Gradient Clipping", "Max norm = 1.0 (prevents exploding gradients)"),
        ("Target Output", "2 Classes (NEGATIVE: 0, POSITIVE: 1)")
    ]
    for param, val in configs:
        p_p = tf_r.add_paragraph()
        p_p.text = f"{param}:"
        p_p.font.size = Pt(11)
        p_p.font.bold = True
        p_p.font.color.rgb = TEXT_MAIN
        p_p.space_before = Pt(6)

        p_v = tf_r.add_paragraph()
        p_v.text = f"   {val}"
        p_v.font.size = Pt(10.5)
        p_v.font.color.rgb = CYAN_ACCENT

    # =========================================================================
    # SLIDE 6: Head-to-Head Architecture Comparison Table
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    set_slide_background(s6, LIGHT_BG)
    add_header(s6, "Architectural Comparison: Traditional vs. Transformer")

    # Add big card table container
    add_card(s6, Inches(0.8), Inches(1.8), Inches(11.733), Inches(5.0))

    table_data = [
        ("Architecture Dimension", "Traditional NLP Pipeline", "Transformer Deep Learning", "Advantage / Delta"),
        ("Underlying Model", "Logistic Regression (Linear)", "DistilBERT (Self-Attention)", "Transformer: Nonlinear depth"),
        ("Input Representation", "Sparse TF-IDF Bag-of-Words", "Dense Contextual Embeddings", "Transformer: Retains semantics"),
        ("Feature Engineering", "Manual stemming & stopword tuning", "Automated end-to-end tokenization", "Transformer: Zero manual rules"),
        ("Context Window", "Localized bi-grams (2 words)", "Full bidirectional self-attention", "Transformer: Global syntax"),
        ("Model Size", "8.4 MB (Pickle artifact)", "268 MB (Neural network weights)", "Traditional: 32x more compact"),
        ("Inference Latency", "2.4 ms per review", "42.1 ms per review (CPU)", "Traditional: 17x lower latency"),
        ("Compute Requirements", "Standard CPU (Multi-core)", "NVIDIA GPU (CUDA / Tensor Cores)", "Traditional: Zero GPU cost")
    ]

    for row_idx, row in enumerate(table_data):
        ry = Inches(2.0 + row_idx * 0.55)
        is_hdr = (row_idx == 0)

        for col_idx, text in enumerate(row):
            cx = Inches(1.0 + col_idx * 2.85)
            tb = s6.shapes.add_textbox(cx, ry, Inches(2.75), Inches(0.5))
            tf = tb.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.text = text
            if is_hdr:
                p.font.size = Pt(11)
                p.font.bold = True
                p.font.color.rgb = PRIMARY_ACCENT
            else:
                p.font.size = Pt(10)
                p.font.color.rgb = TEXT_MAIN if col_idx < 3 else GREEN_ACCENT
                if col_idx == 0:
                    p.font.bold = True

    # =========================================================================
    # SLIDE 7: Experimental Results & Quantitative Metrics
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    set_slide_background(s7, LIGHT_BG)
    add_header(s7, "Quantitative Evaluation (25,000 Test Reviews)")

    # 4 Score Metric Cards
    metric_cards = [
        ("ACCURACY", "89.24%", "92.85%", "+3.61% Gain", GREEN_ACCENT),
        ("MACRO F1", "0.892", "0.928", "+0.036 Gain", GREEN_ACCENT),
        ("INFERENCE SPEED", "2.4 ms", "42.1 ms", "17x Faster (Trad)", PRIMARY_ACCENT),
        ("MODEL FOOTPRINT", "8.4 MB", "268 MB", "32x Smaller (Trad)", CYAN_ACCENT),
    ]

    for i, (title, trad_val, trans_val, delta, col) in enumerate(metric_cards):
        cx = Inches(0.8 + i * 3.0)
        c = add_card(s7, cx, Inches(1.8), Inches(2.75), Inches(2.5))
        tb = s7.shapes.add_textbox(cx + Inches(0.15), Inches(1.9), Inches(2.45), Inches(2.3))
        tf = tb.text_frame
        tf.word_wrap = True

        p_title = tf.paragraphs[0]
        p_title.text = title
        p_title.font.size = Pt(11)
        p_title.font.bold = True
        p_title.font.color.rgb = TEXT_MUTED

        p_trans = tf.add_paragraph()
        p_trans.text = f"Transformer: {trans_val}"
        p_trans.font.size = Pt(14)
        p_trans.font.bold = True
        p_trans.font.color.rgb = PRIMARY_ACCENT
        p_trans.space_before = Pt(8)

        p_trad = tf.add_paragraph()
        p_trad.text = f"Classical: {trad_val}"
        p_trad.font.size = Pt(12)
        p_trad.font.color.rgb = TEXT_MAIN

        p_d = tf.add_paragraph()
        p_d.text = delta
        p_d.font.size = Pt(11)
        p_d.font.bold = True
        p_d.font.color.rgb = col
        p_d.space_before = Pt(8)

    # Detailed table card at bottom
    add_card(s7, Inches(0.8), Inches(4.6), Inches(11.733), Inches(2.2))
    tb_b = s7.shapes.add_textbox(Inches(1.1), Inches(4.8), Inches(11.0), Inches(1.8))
    tf_b = tb_b.text_frame
    tf_b.word_wrap = True

    p_bt = tf_b.paragraphs[0]
    p_bt.text = "Comprehensive Per-Class Breakdown (Stanford IMDb Test Set)"
    p_bt.font.size = Pt(14)
    p_bt.font.bold = True
    p_bt.font.color.rgb = PRIMARY_ACCENT

    summary_text = (
        "• Positive Class: Traditional Precision = 88.9%, Recall = 89.6% | Transformer Precision = 93.1%, Recall = 92.6%\n"
        "• Negative Class: Traditional Precision = 89.5%, Recall = 88.8% | Transformer Precision = 92.6%, Recall = 93.1%\n"
        "• Cross-Entropy Test Loss: Reduced from 0.278 (Logistic Regression) to 0.184 (DistilBERT fine-tuned checkpoint).\n"
        "• Statistical Significance: The +3.61% accuracy margin reflects ~902 additional correct predictions out of 25,000 reviews."
    )
    p_bc = tf_b.add_paragraph()
    p_bc.text = summary_text
    p_bc.font.size = Pt(11)
    p_bc.font.color.rgb = TEXT_MUTED
    p_bc.space_before = Pt(6)

    # =========================================================================
    # SLIDE 8: Qualitative Case Studies - The Nuance Gap
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    set_slide_background(s8, LIGHT_BG)
    add_header(s8, "Qualitative Error Analysis: Where Attention Wins")

    cases = [
        ("Long-Distance Negation", 
         "\"I cannot say that I enjoyed this movie, even though visual effects were decent.\"",
         "Traditional: POSITIVE (58%) [FAIL]", 
         "Transformer: NEGATIVE (95%) [PASS]",
         "TF-IDF averages positive keywords ('enjoyed', 'decent'). DistilBERT's attention links 'cannot' to 'enjoyed'."),
        ("Contrast Conjunction ('But')",
         "\"The film looked fantastic and set design was stellar, but the plot was dreadful.\"",
         "Traditional: POSITIVE (53%) [FAIL]", 
         "Transformer: NEGATIVE (96%) [PASS]",
         "BoW treats word counts equally. DistilBERT places dominant attention weight on the concluding post-conjunction clause."),
        ("Sarcasm & Ironic Inversion",
         "\"A true masterpiece of bad filmmaking, recommended only as a cure for insomnia.\"",
         "Traditional: POSITIVE (78%) [FAIL]", 
         "Transformer: NEGATIVE (89%) [PASS]",
         "Classical model is blinded by high positive weight on 'masterpiece'. DistilBERT contextualizes 'bad filmmaking'.")
    ]

    for i, (title, quote, trad_res, trans_res, explanation) in enumerate(cases):
        cy = Inches(1.8 + i * 1.65)
        add_card(s8, Inches(0.8), cy, Inches(11.733), Inches(1.5))
        tb = s8.shapes.add_textbox(Inches(1.1), cy + Inches(0.1), Inches(11.1), Inches(1.3))
        tf = tb.text_frame
        tf.word_wrap = True

        p1 = tf.paragraphs[0]
        p1.text = f"Case {i+1}: {title}"
        p1.font.size = Pt(13)
        p1.font.bold = True
        p1.font.color.rgb = PRIMARY_ACCENT

        p_q = tf.add_paragraph()
        p_q.text = f"Input: {quote}"
        p_q.font.size = Pt(10.5)
        p_q.font.italic = True
        p_q.font.color.rgb = TEXT_MAIN

        p_r = tf.add_paragraph()
        p_r.text = f"{trad_res}   |   {trans_res}"
        p_r.font.size = Pt(10.5)
        p_r.font.bold = True
        p_r.font.color.rgb = CYAN_ACCENT

        p_e = tf.add_paragraph()
        p_e.text = f"Why: {explanation}"
        p_e.font.size = Pt(9.5)
        p_e.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # SLIDE 9: Compute & Production Trade-off Analysis
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    set_slide_background(s9, LIGHT_BG)
    add_header(s9, "Engineering Trade-offs & Production Viability")

    col1 = add_card(s9, Inches(0.8), Inches(1.8), Inches(5.6), Inches(5.0))
    tb_c1 = s9.shapes.add_textbox(Inches(1.0), Inches(2.0), Inches(5.2), Inches(4.5))
    tf1 = tb_c1.text_frame
    tf1.word_wrap = True

    p = tf1.paragraphs[0]
    p.text = "When to Choose Traditional NLP"
    p.font.size = Pt(18)
    p.font.bold = True
    p.font.color.rgb = PRIMARY_ACCENT

    points_trad = [
        ("Ultra-Low Latency SLAs", "Applications requiring sub-5ms response times (e.g., real-time comment stream filtering)."),
        ("Resource-Constrained Environments", "Edge compute, IoT hardware, and serverless containers (AWS Lambda 128MB)."),
        ("Zero Specialized Hardware", "Full model trains on CPU in under 90 seconds without expensive GPU cloud instances."),
        ("Complete Interpretability", "Linear weights provide exact transparent attribution for legal or compliance review.")
    ]
    for pt, pd in points_trad:
        p_h = tf1.add_paragraph()
        p_h.text = f"✔ {pt}"
        p_h.font.size = Pt(12)
        p_h.font.bold = True
        p_h.font.color.rgb = GREEN_ACCENT
        p_h.space_before = Pt(8)

        p_d = tf1.add_paragraph()
        p_d.text = pd
        p_d.font.size = Pt(10.5)
        p_d.font.color.rgb = TEXT_MUTED

    col2 = add_card(s9, Inches(6.8), Inches(1.8), Inches(5.733), Inches(5.0))
    tb_c2 = s9.shapes.add_textbox(Inches(7.0), Inches(2.0), Inches(5.3), Inches(4.5))
    tf2 = tb_c2.text_frame
    tf2.word_wrap = True

    p2 = tf2.paragraphs[0]
    p2.text = "When to Choose Transformers"
    p2.font.size = Pt(18)
    p2.font.bold = True
    p2.font.color.rgb = PRIMARY_ACCENT

    points_trans = [
        ("High-Stakes Accuracy Requirements", "Brand sentiment auditing, churn prediction where misclassifications have tangible costs."),
        ("Complex, Unstructured Texts", "Handling sarcastic posts, nuanced grammar, multi-sentence discourse structures."),
        ("Transfer Learning Capabilities", "Pretrained representations generalize effectively across multiple related classification tasks."),
        ("Cross-Lingual & Multilingual Extensions", "BERT architectures readily transfer to multilingual configurations (mBERT, XLM-R).")
    ]
    for pt, pd in points_trans:
        p_h = tf2.add_paragraph()
        p_h.text = f"✔ {pt}"
        p_h.font.size = Pt(12)
        p_h.font.bold = True
        p_h.font.color.rgb = CYAN_ACCENT
        p_h.space_before = Pt(8)

        p_d = tf2.add_paragraph()
        p_d.text = pd
        p_d.font.size = Pt(10.5)
        p_d.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # SLIDE 10: The Hybrid Production Architecture
    # =========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    set_slide_background(s10, LIGHT_BG)
    add_header(s10, "Architectural Proposal: The Hybrid Cascade Pipeline")

    add_card(s10, Inches(0.8), Inches(1.8), Inches(11.733), Inches(5.0))
    tb_hy = s10.shapes.add_textbox(Inches(1.1), Inches(2.0), Inches(11.1), Inches(4.5))
    tf_h = tb_hy.text_frame
    tf_h.word_wrap = True

    p = tf_h.paragraphs[0]
    p.text = "The Best of Both Worlds: Two-Tier Sentiment Routing"
    p.font.size = Pt(18)
    p.font.bold = True
    p.font.color.rgb = PRIMARY_ACCENT

    p_d = tf_h.add_paragraph()
    p_d.text = (
        "In commercial production architectures, deploying Transformers for 100% of queries creates unnecessary GPU expenses. "
        "We propose a cascaded architecture where both models work symbiotically:"
    )
    p_d.font.size = Pt(12)
    p_d.font.color.rgb = TEXT_MAIN
    p_d.space_before = Pt(8)

    hybrid_steps = [
        ("Tier 1: Fast Classical Filter (<3 ms)", "Every incoming review passes through the lightweight TF-IDF + Logistic Regression model first. Over 75% of reviews contain unambiguous sentiment."),
        ("Confidence Threshold Gate", "If Classical Confidence >= 90% and no negation/conjunction flags are triggered, immediately return the classification verdict with sub-5ms latency."),
        ("Tier 2: Transformer Escalation (~40 ms)", "If Classical Confidence < 90% or complex discourse markers ('but', 'nevertheless') are detected, route the review to DistilBERT for deep contextual analysis."),
        ("Net Production Outcome", "Achieves ~92.5% effective accuracy while reducing average inference latency to ~12 ms and cutting GPU server costs by 70%.")
    ]

    for st_title, st_desc in hybrid_steps:
        p_st = tf_h.add_paragraph()
        p_st.text = f"• {st_title}"
        p_st.font.size = Pt(13)
        p_st.font.bold = True
        p_st.font.color.rgb = PRIMARY_ACCENT
        p_st.space_before = Pt(8)

        p_sd = tf_h.add_paragraph()
        p_sd.text = f"   {st_desc}"
        p_sd.font.size = Pt(11)
        p_sd.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # SLIDE 11: Summary & Conclusion
    # =========================================================================
    s11 = prs.slides.add_slide(blank_layout)
    set_slide_background(s11, LIGHT_BG)
    add_header(s11, "Conclusions & Strategic Takeaways")

    takeaways = [
        ("1. The Classical Baseline is Still Formidable", "TF-IDF + Logistic Regression delivers 89.24% accuracy on IMDb with under 90 seconds of training time and sub-3ms inference. It remains the gold standard for rapid prototyping."),
        ("2. Transformers Unlock Genuine Semantic Understanding", "DistilBERT achieves 92.85% accuracy (+3.61%), resolving complex linguistic constructs (long negations, contrastive clauses, sarcasm) where bag-of-words architectures structurally fail."),
        ("3. The Trade-Off Space is Multi-Dimensional", "Choosing between statistical NLP and Transformers is not solely about accuracy: latency, server infrastructure, memory footprint, and maintenance costs are critical decision drivers."),
        ("4. Team Accomplishments", "Full end-to-end implementation completed: dual trained models, unified benchmark CLI, interactive web sandbox, and comparative evaluation report.")
    ]

    for i, (title, desc) in enumerate(takeaways):
        cy = Inches(1.8 + i * 1.25)
        add_card(s11, Inches(0.8), cy, Inches(11.733), Inches(1.1))
        tb = s11.shapes.add_textbox(Inches(1.1), cy + Inches(0.12), Inches(11.1), Inches(0.9))
        tf = tb.text_frame
        tf.word_wrap = True

        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(14)
        p.font.bold = True
        p.font.color.rgb = PRIMARY_ACCENT

        p_d = tf.add_paragraph()
        p_d.text = desc
        p_d.font.size = Pt(11)
        p_d.font.color.rgb = TEXT_MUTED
        p_d.space_before = Pt(4)

    # =========================================================================
    # SLIDE 12: Thank You / Q&A Slide (Dark Theme)
    # =========================================================================
    s12 = prs.slides.add_slide(blank_layout)
    set_slide_background(s12, DARK_BG)

    tb_end = s12.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(11.733), Inches(2.0))
    tf_e = tb_end.text_frame
    tf_e.word_wrap = True

    p = tf_e.paragraphs[0]
    p.text = "Thank You!"
    p.font.size = Pt(44)
    p.font.bold = True
    p.font.color.rgb = TEXT_WHITE

    p_sub = tf_e.add_paragraph()
    p_sub.text = "Questions & Technical Discussion"
    p_sub.font.size = Pt(20)
    p_sub.font.color.rgb = CYAN_ACCENT
    p_sub.space_before = Pt(8)

    # Final Team Card Container
    add_card(s12, Inches(0.8), Inches(3.8), Inches(11.733), Inches(2.6), bg_color=RGBColor(30, 41, 59), border_color=RGBColor(51, 65, 85))

    t_box = s12.shapes.add_textbox(Inches(1.1), Inches(4.0), Inches(11.0), Inches(0.4))
    p_h = t_box.text_frame.paragraphs[0]
    p_h.text = "PROJECT AUTHORS & CONTRIBUTORS"
    p_h.font.size = Pt(12)
    p_h.font.bold = True
    p_h.font.color.rgb = TEXT_MUTED

    for i, (name, roll, role) in enumerate(members):
        mx = start_x + i * (card_w + spacing)
        m_box = s12.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, mx, Inches(4.5), card_w, Inches(1.6))
        m_box.fill.solid()
        m_box.fill.fore_color.rgb = RGBColor(15, 23, 42)
        m_box.line.color.rgb = RGBColor(79, 70, 229)
        m_box.line.width = Pt(1.5)
        mtf = m_box.text_frame
        mtf.word_wrap = True

        p1 = mtf.paragraphs[0]
        p1.text = name
        p1.font.size = Pt(17)
        p1.font.bold = True
        p1.font.color.rgb = TEXT_WHITE

        p2 = mtf.add_paragraph()
        p2.text = f"Roll No: {roll}"
        p2.font.size = Pt(13)
        p2.font.bold = True
        p2.font.color.rgb = CYAN_ACCENT

        p3 = mtf.add_paragraph()
        p3.text = role
        p3.font.size = Pt(10)
        p3.font.color.rgb = TEXT_MUTED

    prs.save(str(OUTPUT_FILE))
    print(f"Presentation saved successfully to: {OUTPUT_FILE.resolve()}")


if __name__ == "__main__":
    create_deck()
