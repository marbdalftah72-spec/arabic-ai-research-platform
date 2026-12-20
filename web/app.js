"use strict";
/* Arabic AI Research Platform dashboard.
   Standalone: no network calls, no external assets.  All data below is
   embedded and labelled: either the tiny hand-written demo corpus, or
   numbers measured by running the Python CLI / benchmark runner on that
   demo data (see benchmarks/run_benchmarks.py).  Nothing here is a
   published-benchmark result and no foundation model is involved. */

/* ============================ embedded data ============================ */

const DEMO_DOCS = [
  { id: "doc-01", title: "معالجة اللغة العربية", dialect: "msa", domain: "nlp",
    text: "تُعدّ معالجة اللغة العربية الطبيعية مجالًا بحثيًا يدرس كيفية فهم الحاسوب للنصوص العربية وتحليلها. وتشمل مهام هذا المجال التحليل الصرفي والترجمة الآلية وتلخيص النصوص والتعرف على الكيانات المسماة. وتواجه العربية تحديات خاصة مثل الاشتقاق الغني وغياب التشكيل في معظم النصوص المكتوبة." },
  { id: "doc-02", title: "الاسترجاع المعزز بالتوليد", dialect: "msa", domain: "rag",
    text: "يجمع الاسترجاع المعزز بالتوليد بين محرك بحث يسترجع المقاطع ذات الصلة ونموذج لغوي يصوغ الإجابة اعتمادًا على تلك المقاطع. وتساعد الاستشهادات بالمصادر على التحقق من صحة الإجابة وتقليل الهلوسة. وعند غياب الأدلة الكافية ينبغي للنظام أن يمتنع عن الإجابة بدلًا من اختلاق معلومات غير موثقة." },
  { id: "doc-03", title: "التعرف الضوئي على الحروف العربية", dialect: "msa", domain: "ocr",
    text: "يحوّل التعرف الضوئي على الحروف صور المستندات إلى نص قابل للتحرير والبحث. وتتأثر دقة التعرف على العربية بتشابك الحروف وتعدد أشكال الحرف الواحد بحسب موقعه في الكلمة. وتساعد مرحلة التصحيح اللاحق في إصلاح الأخطاء الشائعة مثل الخلط بين التاء المربوطة والهاء أو بين الألف المقصورة والياء." },
  { id: "doc-04", title: "التعرف على الكلام العربي", dialect: "msa", domain: "speech",
    text: "يحوّل التعرف التلقائي على الكلام الإشارة الصوتية إلى نص مكتوب. ويُقاس أداء أنظمة التعرف بمعدل خطأ الكلمات الذي يقارن النص المنتج بالنص المرجعي. وتؤثر اللهجات المحلية والضوضاء الخلفية وتداخل المتحدثين في دقة التعرف على الكلام العربي تأثيرًا واضحًا." },
  { id: "doc-05", title: "اللهجات العربية", dialect: "msa", domain: "dialect",
    text: "تتنوع اللهجات العربية بين المصرية والشامية والخليجية والمغاربية والعراقية، وتختلف في المفردات والنطق وبعض التراكيب النحوية. ويساعد التعرف الآلي على اللهجة في تكييف أنظمة الترجمة والبحث الصوتي مع المستخدم. وتعتمد النماذج الحديثة على مدونات نصية موسومة باللهجة لكل منطقة." },
  { id: "doc-06", title: "تقييم النماذج اللغوية", dialect: "msa", domain: "evaluation",
    text: "يعتمد تقييم النماذج اللغوية على مجموعات اختبار موثقة ومقاييس واضحة مثل الدقة ودرجة إف واحد والاستدعاء عند عدد محدد من النتائج. ويجب الإعلان عن حجم مجموعة الاختبار ومصدرها حتى لا تُفسَّر النتائج على أنها ادعاءات عامة. كما ينبغي فصل بيانات التدريب عن بيانات الاختبار فصلًا تامًا لمنع التسرب." },
  { id: "doc-07", title: "كلام مصري يومي", dialect: "egyptian", domain: "daily",
    text: "إزيك عامل إيه النهارده؟ أنا عايز أروح السوق دلوقتي علشان أشتري حاجات للبيت، وكده كمان هعدي على صاحبي. الجو حر أوي ومفيش هوا خالص، يلا بينا نتحرك قبل الزحمة ما تزيد." },
  { id: "doc-08", title: "كلام شامي يومي", dialect: "levantine", domain: "daily",
    text: "شو أخبارك اليوم؟ بدي روح عالسوق هلق لأني لازم اشتري غراض للبيت. الطقس كتير حلو والجو منيح، هيك منقدر نمشي على مهلنا. ليش ما بتجي معي ومنرجع سوا قبل ما تعتم الدنيا؟" },
  { id: "doc-09", title: "كلام خليجي يومي", dialect: "gulf", domain: "daily",
    text: "شلونك عساك طيب؟ أبي أروح السوق الحين لأن عندي أغراض وايد لازم أشتريها. الجو زين اليوم وما فيه غبار، وهني قريب من البيت فما يحتاج سيارة. إذا خلصت بدري نمر على الأهل ونشرب قهوة عندهم." },
  { id: "doc-10", title: "كلام مغاربي يومي", dialect: "maghrebi", domain: "daily",
    text: "كيفاش راك اليوم؟ بغيت نمشي للسوق دابا حيث خاصني نشري بزاف ديال الحوايج للدار. الجو مزيان والشمس طالعة، واخا نمشيو على رجلينا بلا ما ناخدو الطوبيس. إلا سالينا بكري غادي نرجعو ونشربو أتاي مع العائلة." },
  { id: "doc-11", title: "كلام عراقي يومي", dialect: "iraqi", domain: "daily",
    text: "شلونك شكو ماكو؟ هسه أريد أروح للسوك لأن عندي هواية شغلات لازم أشتريها للبيت. الجو اليوم زين وماكو تراب، فخلينا نطلع قبل ما تصير ازدحام بالشارع. إذا خلصنا من وكت نمر على الأهل ونشرب چاي عدهم." },
  { id: "doc-12", title: "مدونات نصية عربية", dialect: "msa", domain: "corpus",
    text: "تُبنى المدونات النصية العربية بجمع نصوص من مصادر متنوعة ثم تنظيفها وإزالة التكرار وتوسيمها بالموضوع واللهجة وتاريخ النشر. وتفيد إحصاءات المدونة مثل عدد الكلمات والأنواع الفريدة وتوزيع الأطوال في فهم طبيعة البيانات قبل التدريب. ويجب احترام حقوق النشر وخصوصية المستخدمين عند جمع أي مدونة." },
  { id: "doc-13", title: "التضمينات الدلالية", dialect: "msa", domain: "embeddings",
    text: "تمثل التضمينات الدلالية الكلمات والجمل في صورة متجهات عددية تلتقط التشابه في المعنى. وتتيح هذه المتجهات البحث الدلالي الذي يجد المقاطع ذات المعنى القريب حتى لو اختلفت الألفاظ. وتُقاس جودة التضمينات عادة بمهام التشابه والاسترجاع والتصنيف على مجموعات اختبار معلنة." },
  { id: "doc-14", title: "التحليل الصرفي العربي", dialect: "msa", domain: "morphology",
    text: "يدرس التحليل الصرفي بنية الكلمة العربية وجذرها ووزنها واللواصق المتصلة بها مثل السوابق واللواحق. ويساعد هذا التحليل في التطبيع النصي والبحث والترجمة لأن الكلمة الواحدة قد تظهر في صور كثيرة. وتعد إزالة التشكيل وتوحيد صور الألف من خطوات التطبيع الشائعة قبل الفهرسة." },
  { id: "doc-15", title: "الترجمة الآلية العربية", dialect: "msa", domain: "translation",
    text: "تنقل الترجمة الآلية النص من لغة إلى أخرى مع الحفاظ على المعنى والأسلوب قدر الإمكان. وتواجه الترجمة من العربية تحديات مثل ترتيب الجملة والضمائر المستترة والفروق اللهجية. ويُقيَّم ناتج الترجمة بمقاييس آلية وبمراجعة بشرية من مترجمين متخصصين في المجال." },
  { id: "doc-16", title: "أخلاقيات البيانات", dialect: "msa", domain: "ethics",
    text: "تتطلب أبحاث الذكاء الاصطناعي احترام خصوصية الأفراد والحصول على الموافقة عند جمع البيانات الشخصية. وينبغي توثيق مصدر البيانات وترخيصها وحدود استخدامها في بطاقة بيانات واضحة. كما يجب فحص التحيز في البيانات والنتائج قبل نشر أي نظام يمس حياة الناس." },
  { id: "doc-17", title: "بحث المعلومات", dialect: "msa", domain: "retrieval",
    text: "يدرس بحث المعلومات كيفية العثور على المستندات ذات الصلة بسؤال المستخدم وترتيبها بحسب أهميتها. وتستخدم الأنظمة الكلاسيكية أوزانًا مثل تكرار المصطلح ومعكوس تكرار المستند أو صيغة بي إم خمسة وعشرين. ويُقاس الأداء بمقاييس مثل الدقة عند عدد من النتائج ومتوسط الرتبة المعكوسة." },
  { id: "doc-18", title: "تلخيص النصوص العربية", dialect: "msa", domain: "summarization",
    text: "يهدف تلخيص النصوص إلى إنتاج نسخة أقصر تحافظ على الأفكار الرئيسية دون إضافة معلومات جديدة. وقد يكون التلخيص استخراجيًا يختار جملًا من النص الأصلي أو تجريديًا يعيد صياغة المعنى. ويحتاج تقييم الملخصات إلى مقارنة المحتوى والطلاقة والوفاء للمصدر." },
];

/* Measured by `python3 -m arabic_ai corpus stats` on the demo corpus
   (built-in engine; sibling corpus module reports its own demo set). */
const CORPUS_STATS = {
  documents: 18, tokens: 710, types: 511, ttr: 0.7197,
  avgTokens: 39.44, arabicRatio: 1.0,
  dialects: { msa: 13, egyptian: 1, levantine: 1, gulf: 1, maghrebi: 1, iraqi: 1 },
  topTerms: [
    ["على", 21], ["في", 14], ["من", 12], ["العربية", 8], ["مثل", 8],
    ["التعرف", 6], ["قبل", 6], ["إلى", 5], ["ما", 5], ["بين", 4],
  ],
};

/* Measured by `python3 -m arabic_ai eval run` (16 demo questions). */
const LEADERBOARD = [
  { system: "bm25", recall_at_1: 1.0, recall_at_3: 1.0, mrr: 1.0,
    keyword_f1: 0.252, abstention_accuracy: 1.0 },
  { system: "tfidf", recall_at_1: 1.0, recall_at_3: 1.0, mrr: 1.0,
    keyword_f1: 0.189, abstention_accuracy: 1.0 },
  { system: "keyword", recall_at_1: 0.857, recall_at_3: 1.0, mrr: 0.917,
    keyword_f1: 0.243, abstention_accuracy: 1.0 },
];

/* Measured by benchmarks/run_benchmarks.py on the labelled demo documents. */
const DIALECT_ACCURACY = [
  { engine: "lexicon-heuristic", accuracy: 0.556, correct: 10, total: 18 },
  { engine: "sibling-naive-bayes", accuracy: 1.0, correct: 18, total: 18 },
];

/* Measured on 8 synthetic OCR pairs (built-in dictionary corrector). */
const OCR_BENCH = {
  pairs: 8, exactBefore: 0.0, exactAfter: 1.0,
  cerBefore: 0.095, cerAfter: 0.0,
};

/* Synthetic reference/hypothesis pairs; aggregate measured by the runner. */
const SPEECH_PAIRS = [
  ["ذهب الطالب إلى الجامعة في الصباح", "ذهب الطالب إلى الجامعة في الصباح"],
  ["أريد حجز تذكرة إلى القاهرة غدا", "أريد حجز تذكره إلى القاهرة غدا"],
  ["الطقس اليوم مشمس والجو لطيف", "الطقس اليوم مشمس والجو"],
  ["افتح الباب من فضلك بسرعة", "افتح الباب من فضلك بسرعة الآن"],
  ["سوف نبدأ الاجتماع بعد عشر دقائق", "سوف نبدأ الاجتماع بعد عشرين دقائق"],
  ["الكتاب الجديد على المكتب الكبير", "الكتاب الجديد على المكتب"],
];
const SPEECH_AGGREGATE = { wer: 0.121, cer: 0.115 };

const DIALECT_NAMES = {
  msa: { ar: "الفصحى الحديثة", en: "MSA" },
  egyptian: { ar: "المصرية", en: "Egyptian" },
  levantine: { ar: "الشامية", en: "Levantine" },
  gulf: { ar: "الخليجية", en: "Gulf" },
  maghrebi: { ar: "المغاربية", en: "Maghrebi" },
  iraqi: { ar: "العراقية", en: "Iraqi" },
  unknown: { ar: "غير محددة", en: "Unknown" },
};

const DIALECT_MARKERS = {
  egyptian: { "عايز": 2, "عاوز": 2, "كده": 2, "اوي": 1.5, "علشان": 1.5,
    "ازيك": 2, "دلوقتي": 2, "مفيش": 2, "بتاع": 1.5, "النهارده": 2,
    "ايه": 1.5, "هروح": 1.5, "عشان": 1, "خالص": 1, "امبارح": 1.5 },
  levantine: { "شو": 2, "بدي": 2, "هلق": 2, "كتير": 1.5, "منيح": 2,
    "هيك": 2, "ليش": 1.5, "وين": 1, "غراض": 1.5, "سوا": 1,
    "لسا": 1.5, "مشان": 1.5, "رح": 1 },
  gulf: { "شلونك": 1.5, "وايد": 2, "الحين": 2, "ابي": 1.5, "زين": 1,
    "هني": 1.5, "عساك": 2, "چذي": 2, "جذي": 2, "شلون": 1.5, "خوش": 1.5 },
  maghrebi: { "بزاف": 2, "دابا": 2, "كيفاش": 2, "مزيان": 2, "بغيت": 2,
    "واخا": 2, "خاصني": 2, "حوايج": 2, "الطوبيس": 2, "اتاي": 2,
    "غادي": 1.5, "ديال": 2, "راك": 1.5, "علاش": 2 },
  iraqi: { "هسه": 2, "شكو": 2, "ماكو": 2, "هواية": 2, "چاي": 2,
    "شلونك": 1.5, "السوك": 2, "عدهم": 1.5, "وكت": 1.5, "كلش": 2 },
  msa: { "لقد": 1.5, "سوف": 1.5, "الذي": 1.5, "التي": 1.5, "يتم": 1,
    "خلال": 1, "وفقا": 1.5, "بينما": 1, "لذلك": 1, "ينبغي": 1.5,
    "تعد": 1, "يشمل": 1, "لدى": 1 },
};

const OCR_DICTIONARY = {
  "اللغه": "اللغة", "العربيه": "العربية", "المدرسه": "المدرسة",
  "الكبيره": "الكبيرة", "المدينه": "المدينة", "الكتابه": "الكتابة",
  "الصحيحه": "الصحيحة", "مهمه": "مهمة", "الجامعه": "الجامعة",
  "متوفره": "متوفرة", "المكتبه": "المكتبة", "القصه": "القصة",
  "القصيره": "القصيرة", "الترجمه": "الترجمة", "بسرعه": "بسرعة",
  "الصفحه": "الصفحة", "الاصطناعى": "الاصطناعي", "الاولى": "الأولى",
  "الجمله": "الجملة", "المقاله": "المقالة", "الدراسه": "الدراسة",
  "النتيجه": "النتيجة", "الطريقه": "الطريقة", "المشكله": "المشكلة",
  "الاجابه": "الإجابة", "السوال": "السؤال",
};

const STOPWORDS = new Set(["في", "من", "الي", "على", "ان", "ما", "لا", "هو",
  "هي", "كان", "مع", "عن", "بعد", "قبل", "عند", "بين", "كل", "اي", "هذا",
  "هذه", "ذلك", "التي", "الذي", "لم", "لن", "قد", "او", "ثم", "حتى", "اذا",
  "the", "a", "an", "of", "to", "in", "is", "what", "how", "why"]);

/* ============================ i18n ============================ */

const I18N = {
  ar: {
    title: "منصة أبحاث الذكاء الاصطناعي العربي",
    subtitle: "مدونات · لهجات · استرجاع معزز بالتوليد · تقييم · تعرف ضوئي · كلام",
    demoBadge: "بيانات تجريبية صغيرة",
    honesty: "تنبيه نطاق صادق: هذه منصة أبحاث وتجريب على مجموعات بيانات تجريبية صغيرة مكتوبة يدويًا. لا تُدرَّب هنا أي نماذج أساس، والأرقام المعروضة مقاسة على البيانات التجريبية نفسها لاختبار الأنابيب والقياس، وليست نتائج معايير منشورة ولا ادعاءات تفوق.",
    tabCorpus: "المدونة", tabDialect: "اللهجات", tabRag: "الاسترجاع والإجابة",
    tabEval: "لوحة التقييم", tabOcr: "التعرف الضوئي", tabSpeech: "الكلام",
    corpusDialects: "توزيع اللهجات في المدونة التجريبية",
    corpusDialectsNote: "١٨ مستندًا تجريبيًا: ١٣ فصحى ومستند واحد لكل لهجة من اللهجات الخمس.",
    corpusTopTerms: "أكثر الكلمات تكرارًا",
    measuredNote: "أرقام مقاسة بتشغيل أمر إحصاءات المدونة على البيانات التجريبية المدمجة.",
    corpusDocs: "مستندات المدونة التجريبية",
    filterDialect: "تصفية باللهجة", searchDocs: "بحث في النصوص",
    dialectTry: "جرّب التعرف على اللهجة",
    dialectHow: "محرك تجريبي شفاف يعتمد على معجم كلمات مميزة لكل لهجة، ويعرض الأدلة التي اعتمد عليها. في حزمة بايثون يوجد مصنف نايف بايز مدرب على أمثلة تجريبية مدمجة.",
    dialectInput: "النص العربي", run: "تشغيل",
    dialectScores: "درجات اللهجات",
    dialectAccuracy: "الدقة المقاسة على المستندات التجريبية الموسومة",
    dialectAccuracyNote: "مقاسة بتشغيل benchmarks/run_benchmarks.py على ١٨ مستندًا تجريبيًا؛ اختبار دخان لا معيار منشور.",
    ragTry: "اسأل المدونة التجريبية",
    ragHow: "استرجاع بكلمات مفتاحية أو TF-IDF أو BM25 ثم إجابة استخراجية بجمل من المصدر مع استشهادات. عند ضعف الأدلة يمتنع النظام عن الإجابة بدل اختلاق معلومة.",
    ragQuestion: "السؤال", ragSystem: "نظام الاسترجاع", ask: "اسأل",
    ragPassages: "المقاطع المسترجعة ودرجاتها",
    evalTitle: "لوحة تقييم أنظمة الاسترجاع والإجابة",
    evalNote: "مقاسة فعليًا بتشغيل eval run على مجموعة أسئلة تجريبية من ١٦ سؤالًا (١٤ قابلة للإجابة وسؤالان بلا إجابة لاختبار الامتناع). ليست قابلة للمقارنة بمعايير عربية منشورة.",
    evalSort: "الترتيب بحسب", evalChartTitle: "مقارنة المقاييس",
    evalMetricsTitle: "شرح المقاييس",
    glossRecall: "نسبة الأسئلة التي ظهر مستندها الصحيح ضمن أول k نتائج.",
    glossMrr: "متوسط مقلوب رتبة أول نتيجة صحيحة؛ يكافئ وضع الصحيح مبكرًا.",
    glossF1: "توافق كلمات الإجابة الاستخراجية مع كلمات مفتاحية متوقعة.",
    glossAbstain: "نسبة الأسئلة بلا إجابة التي امتنع النظام عنها كما يجب.",
    ocrTry: "جرّب تصحيح أخطاء التعرف الضوئي",
    ocrHow: "مصحح لاحق بقاموس تجريبي صغير يعالج خلط التاء المربوطة بالهاء والألف المقصورة بالياء، ويشرح كل تغيير. في حزمة بايثون مصحح أغنى بمعجم ونموذج ثنائي الكلمات.",
    ocrInput: "النص المشوه", correct: "صحّح",
    ocrBench: "قبل التصحيح وبعده (أزواج تجريبية اصطناعية)",
    ocrBenchNote: "٨ أزواج اصطناعية مقاسة بمشغّل القياس؛ تثبت عمل الأنبوب لا جودة نظام إنتاجي.",
    speechTry: "حاسبة معدل خطأ الكلمات والحروف",
    speechHow: "لا يوجد نموذج تعرف على الكلام مدمج؛ هذه أدوات قياس (WER/CER) بمحاذاة ليفنشتاين لتقييم أي نظام خارجي، مع أزواج مرجعية/افتراضية اصطناعية للتوضيح.",
    speechRef: "النص المرجعي", speechHyp: "ناتج نظام التعرف (افتراضي)",
    compute: "احسب", speechPairs: "أزواج تجريبية اصطناعية",
    footer: "منصة أبحاث مفتوحة البنية: كل قسم قابل لاستبدال محركه التجريبي بنموذج أو بيانات حقيقية مع بقاء واجهات القياس نفسها. راجع README ووثائق docs/ لحدود النطاق والأوامر.",
    documents: "مستند", tokens: "كلمة", types: "نوع فريد",
    avgTokens: "متوسط كلمات المستند", arabicRatio: "نسبة العربية",
    all: "الكل", showing: "يظهر", of: "من",
    confidence: "الثقة", evidence: "الأدلة", noEvidence: "لا أدلة لهجية في النص",
    answer: "الإجابة", abstained: "امتنع النظام عن الإجابة لضعف الأدلة في المدونة التجريبية.",
    citations: "الاستشهادات", score: "الدرجة",
    engine: "المحرك", accuracy: "الدقة", correctOf: "صحيح من",
    system: "النظام", metric: "المقياس", before: "قبل", after: "بعد",
    exactMatch: "التطابق التام", meanCer: "متوسط CER",
    corrected: "النص المصحح", changes: "التغييرات", noChanges: "لا تغييرات",
    reference: "المرجع", hypothesis: "الافتراضي",
    substitutions: "استبدال", deletions: "حذف", insertions: "إدخال",
    aggregate: "الإجمالي على الأزواج الاصطناعية الستة",
  },
  en: {
    title: "Arabic AI Research Platform",
    subtitle: "Corpus · Dialects · RAG · Evaluation · OCR · Speech",
    demoBadge: "Tiny demo datasets",
    honesty: "Honest scope: this is a research workbench on tiny hand-written demo datasets. No foundation model is trained here; the numbers shown are measured on the demo data itself to test the pipelines and metrics — not published-benchmark results and not superiority claims.",
    tabCorpus: "Corpus", tabDialect: "Dialects", tabRag: "RAG",
    tabEval: "Leaderboard", tabOcr: "OCR", tabSpeech: "Speech",
    corpusDialects: "Dialect distribution in the demo corpus",
    corpusDialectsNote: "18 demo documents: 13 MSA and one per dialect (five dialects).",
    corpusTopTerms: "Most frequent terms",
    measuredNote: "Measured by running the corpus-stats command on the embedded demo data.",
    corpusDocs: "Demo corpus documents",
    filterDialect: "Filter by dialect", searchDocs: "Search texts",
    dialectTry: "Try dialect identification",
    dialectHow: "A transparent demo engine over per-dialect marker lexicons, showing its evidence. The Python package also ships a Naive-Bayes classifier trained on bundled demo examples.",
    dialectInput: "Arabic text", run: "Run",
    dialectScores: "Dialect scores",
    dialectAccuracy: "Measured accuracy on the labelled demo documents",
    dialectAccuracyNote: "Measured with benchmarks/run_benchmarks.py on 18 demo documents; a smoke test, not a published benchmark.",
    ragTry: "Ask the demo corpus",
    ragHow: "Keyword, TF-IDF or BM25 retrieval, then an extractive answer built from source sentences with citations. On weak evidence the system abstains instead of inventing facts.",
    ragQuestion: "Question", ragSystem: "Retrieval system", ask: "Ask",
    ragPassages: "Retrieved passages and scores",
    evalTitle: "Retrieval / RAG evaluation leaderboard",
    evalNote: "Measured by running eval run on a 16-question demo QA set (14 answerable, 2 unanswerable for abstention). Not comparable to published Arabic benchmarks.",
    evalSort: "Sort by", evalChartTitle: "Metric comparison",
    evalMetricsTitle: "Metric glossary",
    glossRecall: "Share of questions whose gold document appears in the top k.",
    glossMrr: "Mean reciprocal rank of the first correct result; rewards early placement.",
    glossF1: "Keyword overlap F1 between the extractive answer and expected keywords.",
    glossAbstain: "Share of unanswerable questions the system correctly abstained on.",
    ocrTry: "Try OCR post-correction",
    ocrHow: "A small demo-dictionary corrector for ة/ه and ى/ي confusions that explains every change. The Python package ships a richer lexicon + bigram corrector.",
    ocrInput: "Corrupted text", correct: "Correct",
    ocrBench: "Before vs after (synthetic demo pairs)",
    ocrBenchNote: "8 synthetic pairs measured by the benchmark runner; proves the pipeline, not production quality.",
    speechTry: "WER / CER calculator",
    speechHow: "No speech-recognition model is bundled; these are Levenshtein-based measurement tools (WER/CER) for evaluating any external system, with synthetic reference/hypothesis pairs.",
    speechRef: "Reference text", speechHyp: "ASR hypothesis",
    compute: "Compute", speechPairs: "Synthetic demo pairs",
    footer: "An open research platform: every section's demo engine can be swapped for a real model or dataset behind the same measurement interfaces. See README and docs/ for scope and commands.",
    documents: "documents", tokens: "tokens", types: "unique types",
    avgTokens: "avg tokens/doc", arabicRatio: "Arabic ratio",
    all: "All", showing: "Showing", of: "of",
    confidence: "Confidence", evidence: "Evidence",
    noEvidence: "No dialect markers found in the text",
    answer: "Answer",
    abstained: "The system abstained: not enough evidence in the demo corpus.",
    citations: "Citations", score: "score",
    engine: "Engine", accuracy: "Accuracy", correctOf: "correct of",
    system: "System", metric: "Metric", before: "Before", after: "After",
    exactMatch: "Exact match", meanCer: "Mean CER",
    corrected: "Corrected text", changes: "Changes", noChanges: "No changes",
    reference: "Reference", hypothesis: "Hypothesis",
    substitutions: "Substitutions", deletions: "Deletions",
    insertions: "Insertions",
    aggregate: "Aggregate over the six synthetic pairs",
  },
};

let lang = "ar";
const t = (key) => (I18N[lang] && I18N[lang][key]) || I18N.ar[key] || key;
const dialectName = (code) =>
  (DIALECT_NAMES[code] && DIALECT_NAMES[code][lang]) || code;
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
}[c]));

/* ============================ text utilities ============================ */

function normalizeArabic(text) {
  return String(text)
    .normalize("NFC")
    .replace(/[ً-ٰٟۖ-ۭ]/g, "")
    .replace(/ـ/g, "")
    .replace(/[إأآٱ]/g, "ا")
    .replace(/ة/g, "ه")
    .replace(/ى/g, "ي")
    .toLowerCase();
}

function tokenize(text) {
  return normalizeArabic(text).match(/[0-9a-z؀-ۿ]+/g) || [];
}

function contentTokens(text) {
  return tokenize(text).filter((w) => w.length > 1 && !STOPWORDS.has(w));
}

function splitSentences(text) {
  return text.split(/(?<=[.؟!…])\s+/).map((s) => s.trim()).filter(Boolean);
}

/* ============================ charts ============================ */

const CHART_COLORS = ["#0e7c66", "#d9a441", "#3d6db5", "#b5543d",
  "#7a5ba6", "#4f7d3a", "#8a8f98"];

function chartColors() {
  const style = getComputedStyle(document.documentElement);
  return [1, 2, 3, 4, 5, 6].map(
    (i) => style.getPropertyValue(`--chart-${i}`).trim() || CHART_COLORS[i - 1]);
}

function setupCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  if (!canvas.dataset.baseWidth) {
    canvas.dataset.baseWidth = canvas.width;
    canvas.dataset.baseHeight = canvas.height;
  }
  const width = Number(canvas.dataset.baseWidth);
  const height = Number(canvas.dataset.baseHeight);
  canvas.style.width = "100%";
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  ctx.font = "13px Tahoma, Arial, sans-serif";
  return { ctx, width, height };
}

function textColor() {
  return getComputedStyle(document.documentElement)
    .getPropertyValue("--text").trim() || "#1d2733";
}

/* Horizontal bar chart; labels on the start side (RTL-aware). */
function barChart(canvas, labels, values, { max = null, format = null } = {}) {
  const { ctx, width, height } = setupCanvas(canvas);
  const colors = chartColors();
  const rtl = document.documentElement.dir === "rtl";
  const labelW = 110;
  const valueW = 52;
  const plotW = width - labelW - valueW - 16;
  const top = 10;
  const rowH = Math.min(34, (height - top * 2) / Math.max(labels.length, 1));
  const scaleMax = max || Math.max(...values, 0.0001);
  ctx.fillStyle = textColor();
  labels.forEach((label, i) => {
    const y = top + i * rowH;
    const barW = Math.max(2, (values[i] / scaleMax) * plotW);
    const barX = rtl ? width - labelW - barW : labelW;
    ctx.fillStyle = colors[i % colors.length];
    ctx.beginPath();
    ctx.roundRect(barX, y + 3, barW, rowH - 10, 5);
    ctx.fill();
    ctx.fillStyle = textColor();
    ctx.textAlign = rtl ? "right" : "left";
    ctx.fillText(String(label), rtl ? width - 4 : 4, y + rowH / 2 + 4,
      labelW - 10);
    const shown = format ? format(values[i]) : values[i].toFixed(3);
    ctx.textAlign = rtl ? "left" : "right";
    ctx.fillText(shown, rtl ? barX - 6 : barX + barW + 44, y + rowH / 2 + 4);
  });
}

/* Grouped vertical bars: series = [{name, values}], categories = labels. */
function groupedBarChart(canvas, categories, series) {
  const { ctx, width, height } = setupCanvas(canvas);
  const colors = chartColors();
  const padL = 44, padB = 46, padT = 26;
  const plotW = width - padL - 12;
  const plotH = height - padB - padT;
  const groupW = plotW / categories.length;
  const barW = Math.min(26, (groupW - 14) / series.length);
  ctx.strokeStyle = "rgba(128,128,128,0.45)";
  ctx.fillStyle = textColor();
  [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
    const y = padT + plotH * (1 - v);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(width - 12, y); ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(v.toFixed(2), padL - 5, y + 4);
  });
  categories.forEach((cat, gi) => {
    const gx = padL + gi * groupW + (groupW - barW * series.length) / 2;
    series.forEach((s, si) => {
      const h = Math.max(1, s.values[gi] * plotH);
      ctx.fillStyle = colors[si % colors.length];
      ctx.beginPath();
      ctx.roundRect(gx + si * barW, padT + plotH - h, barW - 3, h, 3);
      ctx.fill();
    });
    ctx.fillStyle = textColor();
    ctx.textAlign = "center";
    ctx.fillText(cat, padL + gi * groupW + groupW / 2, height - padB + 18);
  });
  series.forEach((s, si) => {
    const x = padL + si * 92;
    ctx.fillStyle = colors[si % colors.length];
    ctx.fillRect(x, 6, 12, 12);
    ctx.fillStyle = textColor();
    ctx.textAlign = "left";
    ctx.fillText(s.name, x + 16, 16);
  });
}

/* SVG donut with centre total. */
function donutChart(svg, entries) {
  const colors = chartColors();
  const total = entries.reduce((sum, [, v]) => sum + v, 0);
  const cx = 110, cy = 110, r = 82, inner = 48;
  let angle = -Math.PI / 2;
  let paths = "";
  entries.forEach(([, value], i) => {
    const sweep = (value / total) * Math.PI * 2;
    const a1 = angle, a2 = angle + sweep;
    const large = sweep > Math.PI ? 1 : 0;
    const p = (rad, a) => `${(cx + rad * Math.cos(a)).toFixed(1)},` +
      `${(cy + rad * Math.sin(a)).toFixed(1)}`;
    paths += `<path d="M ${p(r, a1)} A ${r} ${r} 0 ${large} 1 ${p(r, a2)} ` +
      `L ${p(inner, a2)} A ${inner} ${inner} 0 ${large} 0 ${p(inner, a1)} Z" ` +
      `fill="${colors[i % colors.length]}" stroke="var(--surface)" ` +
      `stroke-width="2"><title>${esc(entries[i][0])}: ${value}</title></path>`;
    angle = a2;
  });
  svg.innerHTML = paths +
    `<text x="${cx}" y="${cy - 2}" text-anchor="middle" font-size="30" ` +
    `font-weight="800" fill="currentColor">${total}</text>` +
    `<text x="${cx}" y="${cy + 22}" text-anchor="middle" font-size="13" ` +
    `fill="currentColor">${esc(t("documents"))}</text>`;
}

/* ============================ corpus panel ============================ */

function renderCorpusStats() {
  const stats = [
    [CORPUS_STATS.documents, t("documents")],
    [CORPUS_STATS.tokens, t("tokens")],
    [CORPUS_STATS.types, t("types")],
    [CORPUS_STATS.ttr.toFixed(3), "TTR"],
    [CORPUS_STATS.avgTokens, t("avgTokens")],
    [CORPUS_STATS.arabicRatio.toFixed(2), t("arabicRatio")],
  ];
  $("corpusStats").innerHTML = stats.map(([value, label]) =>
    `<div class="card stat-card"><div class="stat-value">${value}</div>` +
    `<div class="stat-label">${esc(label)}</div></div>`).join("");
  const entries = Object.entries(CORPUS_STATS.dialects)
    .map(([code, v]) => [dialectName(code), v]);
  donutChart($("dialectDonut"), entries);
  const colors = chartColors();
  $("dialectLegend").innerHTML = entries.map(([label, v], i) =>
    `<li><span class="swatch" style="background:${colors[i % colors.length]}">` +
    `</span>${esc(label)} — ${v}</li>`).join("");
  barChart($("topTermsChart"),
    CORPUS_STATS.topTerms.map(([term]) => term),
    CORPUS_STATS.topTerms.map(([, count]) => count),
    { format: (v) => String(v) });
}

function renderCorpusDocs() {
  const filter = $("corpusDialectFilter");
  const current = filter.value || "all";
  const codes = ["all", ...Object.keys(DIALECT_NAMES).filter((c) => c !== "unknown")];
  filter.innerHTML = codes.map((code) =>
    `<option value="${code}">${code === "all" ? esc(t("all")) :
      esc(dialectName(code))}</option>`).join("");
  filter.value = codes.includes(current) ? current : "all";
  const query = normalizeArabic($("corpusSearch").value.trim());
  const docs = DEMO_DOCS.filter((doc) =>
    (filter.value === "all" || doc.dialect === filter.value) &&
    (!query || normalizeArabic(doc.title + " " + doc.text).includes(query)));
  $("corpusCount").textContent =
    `${t("showing")} ${docs.length} ${t("of")} ${DEMO_DOCS.length}`;
  $("corpusDocs").innerHTML = docs.map((doc) =>
    `<article class="doc"><h3>${esc(doc.title)}</h3>` +
    `<div class="meta"><span class="tag">${esc(doc.id)}</span>` +
    `<span class="tag gold">${esc(dialectName(doc.dialect))}</span>` +
    `<span class="tag">${esc(doc.domain)}</span></div>` +
    `<p>${esc(doc.text)}</p></article>`).join("");
}

/* ============================ dialect panel ============================ */

function detectDialect(text) {
  const tokens = tokenize(text);
  const scores = {};
  const evidence = {};
  Object.entries(DIALECT_MARKERS).forEach(([dialect, markers]) => {
    scores[dialect] = 0;
    evidence[dialect] = [];
    tokens.forEach((token) => {
      if (markers[token]) {
        scores[dialect] += markers[token];
        if (!evidence[dialect].includes(token)) evidence[dialect].push(token);
      }
    });
  });
  const total = Object.values(scores).reduce((a, b) => a + b, 0);
  const ranked = Object.entries(scores).sort((a, b) => b[1] - a[1]);
  const label = total > 0 && ranked[0][1] > 0 ? ranked[0][0] : "unknown";
  return {
    label,
    confidence: total > 0 ? ranked[0][1] / total : 0,
    ranked, evidence,
  };
}

function renderDialect() {
  const result = detectDialect($("dialectInput").value);
  const evidence = Object.entries(result.evidence)
    .filter(([, words]) => words.length)
    .map(([dialect, words]) =>
      `<div><span class="tag">${esc(dialectName(dialect))}</span>` +
      `${words.map(esc).join("، ")}</div>`).join("");
  $("dialectResult").innerHTML =
    `<div class="result-box"><div class="big">${esc(dialectName(result.label))}` +
    ` <span class="muted">(${esc(result.label)})</span></div>` +
    `<div>${esc(t("confidence"))}: ${(result.confidence * 100).toFixed(0)}%</div>` +
    `<div class="score-bar"><div class="score-fill" ` +
    `style="width:${(result.confidence * 100).toFixed(1)}%"></div></div>` +
    `<div><strong>${esc(t("evidence"))}:</strong>` +
    `${evidence || ` ${esc(t("noEvidence"))}`}</div></div>`;
  barChart($("dialectChart"),
    result.ranked.map(([code]) => dialectName(code)),
    result.ranked.map(([, score]) => score),
    { format: (v) => v.toFixed(1) });
  const engineNames = {
    "lexicon-heuristic": lang === "ar" ? "معجم الكلمات المميزة" : "Marker lexicon",
    "sibling-naive-bayes": lang === "ar" ? "نايف بايز (وحدة شقيقة)" : "Naive Bayes (sibling)",
  };
  $("dialectAccuracyTable").innerHTML =
    `<tr><th>${esc(t("engine"))}</th><th>${esc(t("accuracy"))}</th>` +
    `<th>${esc(t("correctOf"))}</th></tr>` +
    DIALECT_ACCURACY.map((row) =>
      `<tr><td>${esc(engineNames[row.engine] || row.engine)}</td>` +
      `<td class="num">${row.accuracy.toFixed(3)}</td>` +
      `<td class="num">${row.correct} / ${row.total}</td></tr>`).join("");
}

/* ============================ RAG panel ============================ */

function retrieve(query, system, topK = 3) {
  const qTokens = contentTokens(query);
  if (!qTokens.length) return [];
  const docTokens = DEMO_DOCS.map((d) => contentTokens(d.title + " " + d.text));
  const n = DEMO_DOCS.length;
  const df = {};
  docTokens.forEach((toks) => new Set(toks).forEach((w) => {
    df[w] = (df[w] || 0) + 1;
  }));
  const avgLen = docTokens.reduce((a, b) => a + b.length, 0) / n;
  const qCounts = {};
  qTokens.forEach((w) => { qCounts[w] = (qCounts[w] || 0) + 1; });
  const scored = DEMO_DOCS.map((doc, idx) => {
    const counts = {};
    docTokens[idx].forEach((w) => { counts[w] = (counts[w] || 0) + 1; });
    let score = 0;
    if (system === "keyword") {
      score = Object.keys(qCounts).filter((w) => counts[w]).length /
        Math.max(Object.keys(qCounts).length, 1);
    } else if (system === "bm25") {
      const k1 = 1.5, b = 0.75;
      Object.keys(qCounts).forEach((w) => {
        const tf = counts[w] || 0;
        if (!tf) return;
        const idf = Math.log(1 + (n - (df[w] || 0) + 0.5) / ((df[w] || 0) + 0.5));
        const denom = tf + k1 * (1 - b + b * docTokens[idx].length / avgLen);
        score += idf * (tf * (k1 + 1)) / denom;
      });
      score = score / (1 + score);
    } else { /* tfidf cosine */
      const idf = (w) => Math.log(1 + n / (1 + (df[w] || 0)));
      let dot = 0, qNorm = 0, dNorm = 0;
      Object.entries(qCounts).forEach(([w, c]) => {
        qNorm += (c * idf(w)) ** 2;
        if (counts[w]) dot += c * idf(w) ** 2 * (1 + Math.log(counts[w]));
      });
      Object.entries(counts).forEach(([w, c]) => {
        dNorm += ((1 + Math.log(c)) * idf(w)) ** 2;
      });
      score = qNorm && dNorm ? dot / (Math.sqrt(qNorm) * Math.sqrt(dNorm)) : 0;
    }
    return { doc, score };
  }).filter((hit) => hit.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, topK);
  return scored.map((hit, i) => ({ ...hit, rank: i + 1 }));
}

function bestSentence(query, text) {
  const q = new Set(contentTokens(query));
  const sentences = splitSentences(text);
  return sentences.reduce((best, sentence) => {
    const overlap = contentTokens(sentence).filter((w) => q.has(w)).length;
    return overlap > best.overlap ? { sentence, overlap } : best;
  }, { sentence: sentences[0] || text, overlap: -1 }).sentence;
}

function renderRag() {
  const question = $("ragInput").value.trim();
  const system = $("ragSystem").value;
  const hits = retrieve(question, system);
  const strong = hits.filter((hit) => hit.score >= 0.08);
  if (!strong.length) {
    $("ragResult").innerHTML =
      `<div class="result-box abstain"><strong>${esc(t("answer"))}:</strong> ` +
      `${esc(t("abstained"))}</div>`;
  } else {
    const parts = strong.slice(0, 2).map((hit) =>
      `${esc(bestSentence(question, hit.doc.text).replace(/\.$/, ""))} ` +
      `<span class="tag">[${esc(hit.doc.id)}]</span>`);
    $("ragResult").innerHTML =
      `<div class="result-box"><strong>${esc(t("answer"))}:</strong> ` +
      `${parts.join(" ")}<div class="muted">${esc(t("citations"))}: ` +
      `${strong.map((hit) => `[${hit.doc.id}] ${esc(hit.doc.title)} ` +
        `(${hit.score.toFixed(3)})`).join(" · ")}</div></div>`;
  }
  barChart($("ragChart"),
    hits.map((hit) => hit.doc.id),
    hits.map((hit) => hit.score),
    { max: 1, format: (v) => v.toFixed(3) });
  $("ragPassages").innerHTML = hits.map((hit) =>
    `<article class="doc"><h3>${hit.rank}. ${esc(hit.doc.title)}</h3>` +
    `<div class="meta"><span class="tag">${esc(hit.doc.id)}</span>` +
    `<span class="tag gold">${esc(dialectName(hit.doc.dialect))}</span>` +
    `${esc(t("score"))}: ${hit.score.toFixed(4)}</div>` +
    `<p>${esc(bestSentence(question, hit.doc.text))}</p></article>`).join("");
}

/* ============================ eval panel ============================ */

function renderEval() {
  const sortKey = $("evalSort").value;
  const rows = [...LEADERBOARD].sort((a, b) => b[sortKey] - a[sortKey]);
  const columns = [
    ["system", t("system")], ["recall_at_1", "Recall@1"],
    ["recall_at_3", "Recall@3"], ["mrr", "MRR"],
    ["keyword_f1", "Keyword F1"], ["abstention_accuracy", "Abstention"],
  ];
  $("evalTable").innerHTML =
    `<tr>${columns.map(([, label]) => `<th>${esc(label)}</th>`).join("")}</tr>` +
    rows.map((row, i) =>
      `<tr class="${i === 0 ? "winner" : ""}">` +
      columns.map(([key]) => key === "system"
        ? `<td><strong>${esc(row.system)}</strong></td>`
        : `<td class="num">${row[key].toFixed(3)}</td>`).join("") +
      `</tr>`).join("");
  groupedBarChart($("evalChart"),
    LEADERBOARD.map((row) => row.system),
    [
      { name: "Recall@1", values: LEADERBOARD.map((r) => r.recall_at_1) },
      { name: "MRR", values: LEADERBOARD.map((r) => r.mrr) },
      { name: "Kw F1", values: LEADERBOARD.map((r) => r.keyword_f1) },
      { name: "Abstain", values: LEADERBOARD.map((r) => r.abstention_accuracy) },
    ]);
}

/* ============================ OCR panel ============================ */

function ocrCorrect(text) {
  const corrections = [];
  const out = text.replace(/\s+/g, " ").trim().split(" ").map((raw) => {
    const match = raw.match(/^([^\w؀-ۿ]*)(.*?)([^\w؀-ۿ]*)$/);
    const [, lead, core, trail] = match || ["", "", raw, ""];
    const fixed = OCR_DICTIONARY[core];
    if (fixed && fixed !== core) {
      corrections.push([core, fixed]);
      return lead + fixed + trail;
    }
    return raw;
  });
  return { corrected: out.join(" "), corrections };
}

function renderOcr() {
  const result = ocrCorrect($("ocrInput").value);
  $("ocrResult").innerHTML =
    `<div class="result-box"><strong>${esc(t("corrected"))}:</strong> ` +
    `${esc(result.corrected)}<div><strong>${esc(t("changes"))}:</strong> ` +
    `${result.corrections.length
      ? result.corrections.map(([a, b]) =>
          `<span class="tag">${esc(a)} ← ${esc(b)}</span>`).join(" ")
      : esc(t("noChanges"))}</div></div>`;
  groupedBarChart($("ocrChart"),
    [t("exactMatch"), t("meanCer")],
    [
      { name: t("before"), values: [OCR_BENCH.exactBefore, OCR_BENCH.cerBefore] },
      { name: t("after"), values: [OCR_BENCH.exactAfter, OCR_BENCH.cerAfter] },
    ]);
  $("ocrTable").innerHTML =
    `<tr><th>${esc(t("metric"))}</th><th>${esc(t("before"))}</th>` +
    `<th>${esc(t("after"))}</th></tr>` +
    `<tr><td>${esc(t("exactMatch"))}</td>` +
    `<td class="num">${OCR_BENCH.exactBefore.toFixed(3)}</td>` +
    `<td class="num">${OCR_BENCH.exactAfter.toFixed(3)}</td></tr>` +
    `<tr><td>${esc(t("meanCer"))}</td>` +
    `<td class="num">${OCR_BENCH.cerBefore.toFixed(3)}</td>` +
    `<td class="num">${OCR_BENCH.cerAfter.toFixed(3)}</td></tr>`;
}

/* ============================ speech panel ============================ */

function levenshteinOps(ref, hyp) {
  const n = ref.length, m = hyp.length;
  const dp = Array.from({ length: n + 1 }, (_, i) =>
    Array.from({ length: m + 1 }, (_, j) => (i === 0 ? j : j === 0 ? i : 0)));
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= m; j++) {
      dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1,
        dp[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1));
    }
  }
  let subs = 0, dels = 0, ins = 0, i = n, j = m;
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 &&
        dp[i][j] === dp[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1)) {
      if (ref[i - 1] !== hyp[j - 1]) subs++;
      i--; j--;
    } else if (i > 0 && dp[i][j] === dp[i - 1][j] + 1) {
      dels++; i--;
    } else {
      ins++; j--;
    }
  }
  return { subs, dels, ins, errors: subs + dels + ins };
}

function errorRates(reference, hypothesis) {
  const refWords = tokenize(reference);
  const hypWords = tokenize(hypothesis);
  const wordOps = levenshteinOps(refWords, hypWords);
  const refChars = normalizeArabic(reference).replace(/\s/g, "").split("");
  const hypChars = normalizeArabic(hypothesis).replace(/\s/g, "").split("");
  const charOps = levenshteinOps(refChars, hypChars);
  return {
    wer: refWords.length ? wordOps.errors / refWords.length : 0,
    cer: refChars.length ? charOps.errors / refChars.length : 0,
    ...wordOps,
  };
}

function renderSpeech() {
  const rates = errorRates($("speechRef").value, $("speechHyp").value);
  $("speechResult").innerHTML =
    `<div class="result-box"><div class="big">WER ${rates.wer.toFixed(3)}` +
    ` · CER ${rates.cer.toFixed(3)}</div>` +
    `<div>${esc(t("substitutions"))}: ${rates.subs} · ` +
    `${esc(t("deletions"))}: ${rates.dels} · ` +
    `${esc(t("insertions"))}: ${rates.ins}</div></div>`;
  const perPair = SPEECH_PAIRS.map(([ref, hyp]) => errorRates(ref, hyp));
  barChart($("speechChart"),
    perPair.map((_, i) => `#${i + 1}`),
    perPair.map((r) => r.wer),
    { max: Math.max(0.3, ...perPair.map((r) => r.wer)),
      format: (v) => v.toFixed(3) });
  $("speechTable").innerHTML =
    `<tr><th>#</th><th>${esc(t("reference"))}</th>` +
    `<th>${esc(t("hypothesis"))}</th><th>WER</th></tr>` +
    SPEECH_PAIRS.map(([ref, hyp], i) =>
      `<tr><td class="num">${i + 1}</td><td>${esc(ref)}</td>` +
      `<td>${esc(hyp)}</td><td class="num">${perPair[i].wer.toFixed(3)}</td></tr>`
    ).join("");
  $("speechAggregate").textContent =
    `${t("aggregate")}: WER ${SPEECH_AGGREGATE.wer.toFixed(3)} · ` +
    `CER ${SPEECH_AGGREGATE.cer.toFixed(3)}`;
}

/* ============================ wiring ============================ */

const EXAMPLES = {
  dialectExamples: [
    "شو أخبارك؟ بدي روح هلق عالسوق، الجو كتير منيح هيك",
    "شلونك عساك طيب؟ أبي أروح الحين، عندي أغراض وايد",
    "كيفاش راك؟ بغيت نمشي دابا، خاصني بزاف ديال الحوايج",
    "هسه شكو ماكو؟ عندي هواية شغل وكلش تعبان",
    "لقد أعلن المسؤول أن الخطة سوف تنفذ خلال الفترة المقبلة",
  ],
  ragExamples: [
    "كيف تُقاس دقة أنظمة التعرف على الكلام؟",
    "ما اللهجات العربية المذكورة؟",
    "ما سعر تذكرة الطيران إلى القاهرة غدًا؟",
  ],
  ocrExamples: [
    "المدرسه الكبيره في المدينه",
    "الكتابه الصحيحه مهمه للبحث العلمي",
    "الترجمه الآليه تتطور بسرعه كبيره",
  ],
};

function renderExamples() {
  const targets = {
    dialectExamples: "dialectInput",
    ragExamples: "ragInput",
    ocrExamples: "ocrInput",
  };
  Object.entries(EXAMPLES).forEach(([containerId, examples]) => {
    $(containerId).innerHTML = examples.map((example) =>
      `<button type="button" class="chip" data-target="${targets[containerId]}" ` +
      `data-value="${esc(example)}">${esc(example.slice(0, 42))}…</button>`
    ).join("");
  });
  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      $(chip.dataset.target).value = chip.dataset.value;
      renderAll();
    });
  });
}

function renderAll() {
  renderCorpusStats();
  renderCorpusDocs();
  renderDialect();
  renderRag();
  renderEval();
  renderOcr();
  renderSpeech();
}

function applyLanguage(next) {
  lang = next;
  document.documentElement.lang = lang;
  document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    el.textContent = t(el.dataset.i18n);
  });
  $("langToggle").textContent = lang === "ar" ? "EN" : "عربي";
  renderExamples();
  renderAll();
}

document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((other) => {
      other.classList.toggle("is-active", other === tab);
      other.setAttribute("aria-selected", other === tab ? "true" : "false");
    });
    document.querySelectorAll(".panel").forEach((panel) => {
      panel.classList.toggle("is-active",
        panel.id === `panel-${tab.dataset.tab}`);
    });
    renderAll(); /* redraw canvases now that the panel is visible */
  });
});

$("langToggle").addEventListener("click", () =>
  applyLanguage(lang === "ar" ? "en" : "ar"));
$("themeToggle").addEventListener("click", () => {
  const root = document.documentElement;
  root.dataset.theme = root.dataset.theme === "dark" ? "" : "dark";
  renderAll();
});
$("corpusDialectFilter").addEventListener("change", renderCorpusDocs);
$("corpusSearch").addEventListener("input", renderCorpusDocs);
$("dialectRun").addEventListener("click", renderDialect);
$("dialectInput").addEventListener("input", renderDialect);
$("ragRun").addEventListener("click", renderRag);
$("ragSystem").addEventListener("change", renderRag);
$("ragInput").addEventListener("keydown", (event) => {
  if (event.key === "Enter") renderRag();
});
$("evalSort").addEventListener("change", renderEval);
$("ocrRun").addEventListener("click", renderOcr);
$("ocrInput").addEventListener("input", renderOcr);
$("speechRun").addEventListener("click", renderSpeech);
$("speechRef").addEventListener("input", renderSpeech);
$("speechHyp").addEventListener("input", renderSpeech);
window.addEventListener("resize", renderAll);

applyLanguage("ar");
