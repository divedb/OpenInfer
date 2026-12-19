//! The tokenisation corpus shared by the tokenizer, chat and schema fixtures.
//!
//! Every text is either read from the reference tree or built here, so the
//! corpus file is a fixture of its own: the C++ tests tokenise exactly these
//! strings. Random texts come from a fixed ChaCha20 seed and are valid UTF-8.

use std::path::Path;

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

use crate::util::{Result, read_reference_text};

pub struct Text {
    pub id: String,
    pub category: &'static str,
    pub text: String,
}

const HAYSTACK: &str = "infire-server/testdata/wizard of oz.txt";
const TEMPLATE: &str = "infire-server/testdata/chat_template_llama3.jinja";

/// Texts of every category that a streaming decoder is exercised with.
pub const STREAM_CATEGORIES: &[&str] = &[
    "unicode_edges",
    "multilingual",
    "code_and_data",
    "whitespace",
    "numbers",
    "random_ascii",
    "random_latin1",
    "random_bmp",
    "random_cjk",
    "random_emoji",
    "random_combining",
    "random_whitespace",
    "all_bytes",
    "repetition",
];

pub fn corpus(reference: &Path) -> Result<Vec<Text>> {
    let mut texts = Vec::new();
    reference_texts(reference, &mut texts)?;
    unicode_edges(&mut texts);
    whitespace(&mut texts);
    numbers(&mut texts);
    multilingual(&mut texts);
    code_and_data(&mut texts);
    special_token_texts(&mut texts);
    all_bytes(&mut texts);
    repetition(&mut texts);
    random_texts(&mut texts);

    let mut ids = std::collections::BTreeSet::new();
    for text in &texts {
        if !ids.insert(text.id.clone()) {
            return Err(crate::util::HarnessError(format!(
                "duplicate corpus id {}",
                text.id
            )));
        }
    }
    Ok(texts)
}

fn push(texts: &mut Vec<Text>, category: &'static str, id: &str, text: impl Into<String>) {
    texts.push(Text {
        id: id.to_string(),
        category,
        text: text.into(),
    });
}

fn reference_texts(reference: &Path, texts: &mut Vec<Text>) -> Result<()> {
    let haystack = read_reference_text(reference, HAYSTACK)?;
    let template = read_reference_text(reference, TEMPLATE)?;
    let mut paragraphs = haystack.split("\n\n").filter(|p| !p.trim().is_empty());

    // A prefix cut at a character boundary.
    let head: String = haystack.chars().take(1200).collect();
    push(texts, "reference", "haystack_full", haystack.clone());
    push(texts, "reference", "haystack_head_1200_chars", head);
    for (index, paragraph) in paragraphs.by_ref().take(3).enumerate() {
        push(
            texts,
            "reference",
            &format!("haystack_paragraph_{}", index + 1),
            paragraph.trim().to_string(),
        );
    }
    push(
        texts,
        "reference",
        "haystack_paragraph_2001",
        haystack
            .split("\n\n")
            .filter(|p| !p.trim().is_empty())
            .nth(20)
            .unwrap_or_default()
            .trim()
            .to_string(),
    );
    push(texts, "reference", "chat_template_llama3_jinja", template);

    for request in crate::e2e::golden_requests(reference)? {
        if request.name.starts_with("needle") {
            continue;
        }
        let json: serde_json::Value = serde_json::from_str(&request.request_json).unwrap();
        let messages = json["messages"].as_array().unwrap();
        for (index, message) in messages.iter().enumerate() {
            push(
                texts,
                "reference",
                &format!("{}_message_{}", request.name, index + 1),
                message["content"].as_str().unwrap().to_string(),
            );
        }
        if let Some(response) = request.expected_response {
            if !request.expect_difference {
                push(
                    texts,
                    "reference",
                    &format!("{}_expected_response", request.name),
                    response,
                );
            }
        }
    }

    // Strings of the reference's schema and service unit tests.
    let schema = [
        ("schema_system", "You are a helpful assistant."),
        ("schema_user_world_series", "Who won the world series in 2020?"),
        ("schema_prompt_meaning_of_life", "What is the meaning of life?"),
        ("schema_user_strasbourg", "What's the weather in Strasbourg, France?"),
        ("schema_tool_description", "Return the weather for a latitude and longitude"),
        ("schema_tool_name", "getWeather"),
        ("schema_test", "test"),
        ("schema_hello", "hello"),
        ("schema_not_tokenized", "not tokenized"),
        (
            "schema_tool_call_json",
            r#"{"name": "get_weather", "parameters": {"city": "Paris", "unit": "celsius"}}"#,
        ),
    ];
    for (id, text) in schema {
        push(texts, "reference", id, text);
    }
    Ok(())
}

fn unicode_edges(texts: &mut Vec<Text>) {
    let items: &[(&str, &str)] = &[
        ("empty", ""),
        ("space", " "),
        ("two_spaces", "  "),
        ("tab", "\t"),
        ("newline", "\n"),
        ("crlf", "\r\n"),
        ("nbsp", "\u{a0}"),
        ("ideographic_space", "\u{3000}"),
        ("line_separator", "\u{2028}"),
        ("zero_width_space", "a\u{200b}b"),
        ("zero_width_joiner", "a\u{200d}b"),
        ("bom_start", "\u{feff}hello"),
        ("bom_middle", "he\u{feff}llo"),
        ("soft_hyphen", "auto\u{ad}matic"),
        ("control_so", "a\u{1}b"),
        ("control_del", "a\u{7f}b"),
        ("nul", "a\u{0}b"),
        ("combining_acute", "cafe\u{301}"),
        ("precomposed_e_acute", "café"),
        ("decomposed_e_acute", "e\u{301}"),
        ("combining_ring_above", "a\u{30a}"),
        ("multiple_combining", "q\u{301}\u{302}\u{303}"),
        ("emoji_grinning", "😀"),
        ("emoji_skin_tone", "👍🏽"),
        ("emoji_family_zwj", "👨\u{200d}👩\u{200d}👧\u{200d}👦"),
        ("emoji_flag", "🇺🇸"),
        ("emoji_keycap", "1\u{fe0f}\u{20e3}"),
        ("emoji_vs16", "❤️"),
        ("emoji_no_vs16", "❤"),
        ("emoji_tag_sequence", "🏴\u{e0067}\u{e0062}\u{e0065}\u{e006e}\u{e0067}\u{e007f}"),
        ("emoji_misc", "©®™‼⁉ℹ"),
        ("cjk_hanzi", "中文测试"),
        ("cjk_traditional", "繁體中文"),
        ("cjk_hiragana", "ひらがな"),
        ("cjk_katakana", "カタカナ"),
        ("cjk_katakana_prolonged", "ゲーム"),
        ("cjk_halfwidth_katakana", "ｶﾀｶﾅ"),
        ("cjk_hangul", "한국어"),
        ("cjk_hangul_jamo", "\u{1100}\u{1161}\u{11a8}"),
        ("cjk_mixed_ascii", "Hello世界world"),
        ("cjk_punctuation", "你好。世界！？、・「」"),
        ("fullwidth", "Ｈｅｌｌｏ１２３"),
        ("arabic", "مرحبا بالعالم"),
        ("arabic_digits", "٠١٢٣٤٥٦٧٨٩"),
        ("hebrew", "שלום עולם"),
        ("hindi_devanagari", "नमस्ते दुनिया"),
        ("tamil", "வணக்கம்"),
        ("thai", "สวัสดีครับ"),
        ("thai_digits", "๐๑๒๓๔"),
        ("greek", "Γειά σου Κόσμε"),
        ("cyrillic", "Привет мир"),
        ("german_umlauts", "Übergrößenältester"),
        ("french_accents", "Où ça va? Élève à l'école"),
        ("spanish_tilde", "El niño está aquí"),
        ("portuguese", "ação coração"),
        ("nordic", "Ångström smörgåsbord"),
        ("turkish_dotted", "İstanbul ı I"),
        ("ligatures", "ﬁ ﬂ ﬀ office"),
        ("superscript_subscript", "H₂O x²+y²=z²"),
        ("roman_numerals", "Ⅰ Ⅱ Ⅻ Ⅿ"),
        ("circled_numbers", "① ⑪ ㉑"),
        ("math_symbols", "≤ ≥ ≠ ≈ ∞ ∑ ∫ √ π"),
        ("arrows", "→ ← ↑ ↓ ⇔"),
        ("box_drawing", "┌─┬─┐│ ├ ┼ ┤└┴┘"),
        ("braille", "⠓⠑⠇⠇⠕"),
        ("currency", "$ € £ ¥ ￥ ₿"),
        ("ellipsis_dashes", "… — – ‒ - ‥ …"),
        ("quotes", "“double” ‘single’ \"straight\" 'it's'"),
        ("private_use", "\u{e000}\u{e001}"),
        ("hangul_fill", "\u{a0}\u{115f}\u{1160}\u{ffa0}"),
        ("middle_dots", "· ・ ･ • ․"),
        ("contractions_lowercase", "it's we're they've he'll she'd I'm you're"),
        ("contractions_uppercase", "It'S WE'RE THEY'VE HE'LL SHE'D I'M"),
        ("contractions_no_space", "don't.can't?won't!it's"),
        ("letter_digit_mix", "gpt4 claude3.5sonnet v2ray COVID19 x86_64 int8 bf16"),
        ("identifiers", "foo_bar snake_case_name __init__ PascalCaseName camelCase"),
        ("long_word", "pneumonoultramicroscopicsilicovolcanoconiosis antidisestablishmentarianism"),
        ("underscore_runs", "___ ____ a_b__c"),
        ("digit_letter_boundary", "123abc abc123 1a2b3c"),
        ("single_letters", "a b c d e f g h i j k l"),
        ("single_digits", "0 1 2 3 4 5 6 7 8 9"),
        ("punctuation_run", "!!! ??? !!! ??? -- --- ..."),
        ("mixed_punct_letters", "hello,world!foo;bar:baz"),
        ("brackets", "(a)[b]{c}<d>"),
        ("at_hash", "@user #hashtag @# $%^&*"),
        ("backslash", "C:\\path\\to\\file \\n \\t \\\\"),
    ];
    for (id, text) in items {
        push(texts, "unicode_edges", &format!("edge_{id}"), *text);
    }
}

fn whitespace(texts: &mut Vec<Text>) {
    let items: &[(&str, &str)] = &[
        ("leading_space", " hello"),
        ("trailing_space", "hello "),
        ("both_spaces", " hello world "),
        ("multiple_spaces", "a   b"),
        ("tab_between", "a\t\tb"),
        ("newlines_between", "a\n\nb"),
        ("space_newline_space", "a \n b"),
        ("crlf_lines", "line1\r\nline2\r\n"),
        ("blank_lines", "a\n\n\nb"),
        ("trailing_newlines", "hello\n\n\n"),
        ("leading_newlines", "\n\nhello"),
        ("nbsp_between", "a\u{a0}b"),
        ("nbsp_words", "hello\u{a0}world"),
        ("thin_space", "a\u{2009}b"),
        ("em_space", "a\u{2003}b"),
        ("vertical_tab", "a\u{b}b"),
        ("form_feed", "a\u{c}b"),
        ("space_before_punct", "hello , world ."),
        ("space_after_apostrophe", "it 's"),
        ("only_whitespace", " \t\n\r\u{a0}"),
        ("words_single_char_spaces", "a b c d e f g h i j k l m n o p"),
    ];
    for (id, text) in items {
        push(texts, "whitespace", &format!("ws_{id}"), *text);
    }
}

fn numbers(texts: &mut Vec<Text>) {
    let items: &[(&str, &str)] = &[
        ("single", "7"),
        ("two", "42"),
        ("three", "123"),
        ("four", "1234"),
        ("five", "12345"),
        ("seven", "1234567"),
        ("ten", "1234567890"),
        ("decimal", "3.14159"),
        ("comma", "1,000,000"),
        ("percent", "99.9%"),
        ("negative", "-42"),
        ("plus", "+42"),
        ("scientific", "6.022e23"),
        ("hex", "0xDEADBEEF 0x1f"),
        ("version", "v1.2.3-beta"),
        ("date_iso", "2026-12-19"),
        ("date_us", "12/19/2026"),
        ("time", "23:59:59"),
        ("phone", "+1 (555) 123-4567"),
        ("ipv4", "192.168.1.1"),
        ("ordinal", "1st 2nd 3rd 21st"),
        ("fraction", "1/2 3/4"),
        ("leading_zeros", "007 0000"),
        ("big", "12345678901234567890"),
        ("mixed_units", "16GB 4090tokens 8xH200 95%"),
    ];
    for (id, text) in items {
        push(texts, "numbers", &format!("num_{id}"), *text);
    }
}

fn multilingual(texts: &mut Vec<Text>) {
    let items: &[(&str, &str)] = &[
        ("en", "The quick brown fox jumps over the lazy dog."),
        ("zh", "人工智能正在改变世界，机器学习模型越来越大。"),
        ("ja", "東京は日本の首都であり、世界有数の大都市圏を形成している。"),
        ("ko", "서울은 대한민국의 수도이자 최대 도시입니다."),
        ("ar", "الذكاء الاصطناعي يغير العالم بسرعة كبيرة."),
        ("he", "למידת מכונה היא תחום מרתק במדעי המחשב."),
        ("hi", "कृत्रिम बुद्धिमत्ता दुनिया को बदल रही है।"),
        ("th", "ปัญญาประดิษฐ์กำลังเปลี่ยนโลกอย่างรวดเร็ว"),
        ("vi", "Trí tuệ nhân tạo đang thay đổi thế giới."),
        ("ru", "Искусственный интеллект меняет мир."),
        ("uk", "Штучний інтелект змінює світ."),
        ("el", "Η τεχνητή νοημοσύνη αλλάζει τον κόσμο."),
        ("tr", "Yapay zeka dünyayı değiştiriyor. İstanbul'da hava güzel."),
        ("de", "Die künstliche Intelligenz verändert die Welt. Grüße aus München!"),
        ("fr", "L'intelligence artificielle change le monde. Ça va très bien."),
        ("es", "La inteligencia artificial está cambiando el mundo. ¡Hola! ¿Qué tal?"),
        ("pt", "A inteligência artificial está mudando o mundo. Coração, ação."),
        ("it", "L'intelligenza artificiale sta cambiando il mondo."),
        ("nl", "Kunstmatige intelligentie verandert de wereld."),
        ("pl", "Sztuczna inteligencja zmienia świat. Łódź, Kraków."),
        ("cs", "Umělá inteligence mění svět. Příliš žluťoučký kůň."),
        ("fa", "هوش مصنوعی دنیا را تغییر می‌دهد."),
        ("ur", "مصنوعی ذہانت دنیا کو بدل رہی ہے۔"),
        ("bn", "কৃত্রিম বুদ্ধিমত্তা বিশ্বকে বদলে দিচ্ছে।"),
        ("ta", "செயற்கை நுண்ணறிவு உலகை மாற்றுகிறது."),
        ("te", "కృత్రిమ మేధ ప్రపంచాన్ని మారుస్తోంది."),
        ("mixed_cjk_ascii", "今天是 2026 年，GPT-5 已经发布。"),
        ("mixed_rtl_ltr", "Hello مرحبا world שלום"),
        ("mixed_sentence", "I love 東京, 파리, and Πολυχώρος! 🎌"),
        ("emoji_sentence", "Great job! 🎉🎉🎉 Keep it up 💪🏽 👍"),
        ("transliterated", "ni hao 世界 konnichiwa 世界 annyeong 세계"),
    ];
    for (id, text) in items {
        push(texts, "multilingual", &format!("multi_{id}"), *text);
    }
}

fn code_and_data(texts: &mut Vec<Text>) {
    let items: &[(&str, &str)] = &[
        ("python", "def fibonacci(n: int) -> int:\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n"),
        ("rust", "fn main() {\n    let v: Vec<u32> = (0..10).collect();\n    println!(\"{:?}\", v);\n}"),
        ("c", "#include <stdio.h>\n\nint main(void) {\n    printf(\"Hello, World!\\n\");\n    return 0;\n}\n"),
        ("json", r#"{"name": "infire", "version": "2025.4.0", "gpu": true, "tps": [1.5, null, 2e3]}"#),
        ("json_nested", r#"{"a":{"b":[{"c":1},{"d":"é"}]},"e":{},"f":[]}"#),
        ("xml", "<root attr=\"1\"><child>text</child><!-- comment --></root>"),
        ("html", "<!DOCTYPE html>\n<html><body class=\"x\"><p>Hello &amp; goodbye</p></body></html>"),
        ("sql", "SELECT id, name FROM users WHERE age > 21 AND name LIKE 'A%' ORDER BY id DESC LIMIT 10;"),
        ("shell", "export PATH=$PATH:/usr/local/cuda/bin && ls -la | grep -c '\\.safetensors$'"),
        ("url", "https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/resolve/main/tokenizer.json?download=true#frag"),
        ("url_query", "https://example.com/search?q=a+b&lang=zh-CN&n=10%20&x=\"y\""),
        ("email", "first.last+tag@example.co.uk"),
        ("windows_path", "C:\\Users\\test\\AppData\\Local\\Temp\\model.safetensors"),
        ("unix_path", "/usr/local/cuda-13.0/include/cccl /home/user/.cache/huggingface/hub"),
        ("markdown", "# Title\n\n## Section\n\n- item one\n- item two\n\n```rust\nlet x = 1;\n```\n"),
        ("yaml", "model:\n  type: llama\n  layers: 32\n  dtype: bfloat16\n"),
        ("toml", "[package]\nname = \"infire\"\nversion = \"2025.4.0\"\n"),
        ("latex", "\\begin{equation}\nE = mc^2\n\\end{equation}\n"),
        ("tool_call", "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Strasbourg\", \"units\": \"metric\"}}"),
        ("csv", "id,name,value\n1,alpha,3.14\n2,beta,2.72\n"),
        ("base64", "U3RhbmRhcmQgVG9rZW4gQ29uc2lkZXJzIGFwaSBhbmQgYmFzZTY0IHN0cmluZ3M="),
        ("hex_dump", "00 1f 3e 7f 80 aa ff  de ad be ef"),
        ("whitespace_code", "if   x :\n\treturn\t\t1\n"),
        ("tabs_indent", "\tdef f():\t\treturn 1\n"),
        ("prompt_few_shot", "Q: 2+2?\nA: 4\nQ: 3+3?\nA: 6\nQ: 4+4?\nA:"),
    ];
    for (id, text) in items {
        push(texts, "code_and_data", &format!("code_{id}"), *text);
    }
}

fn special_token_texts(texts: &mut Vec<Text>) {
    let items: &[&str] = &[
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|finetune_right_pad_id|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|eot_id|>",
        "<|python_tag|>",
        "<|reserved_special_token_0|>",
        "[INST]",
        "[/INST]",
        "<<SYS>>",
        "<s>",
        "</s>",
        "[PAD]",
        "<|im_start|>",
        "<|im_end|>",
        "<tool_call>",
        "</tool_call>",
        "<think>",
        "</think>",
        "<|begin_of_text|>Hello<|eot_id|>",
        "<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>",
        "<|begin_of_text",
        "begin_of_text|>",
        "<| eot_id |>",
        "[inst]",
        "<|begin_of_text|><|begin_of_text|>",
    ];
    for (index, text) in items.iter().enumerate() {
        push(
            texts,
            "special_token_texts",
            &format!("special_{index}"),
            *text,
        );
    }
}

fn all_bytes(texts: &mut Vec<Text>) {
    let latin1: String = (0u32..=0xFF).filter_map(char::from_u32).collect();
    push(texts, "all_bytes", "bytes_latin1_ascending", latin1.clone());
    push(
        texts,
        "all_bytes",
        "bytes_latin1_descending",
        latin1.chars().rev().collect::<String>(),
    );
    let mut shuffled = latin1.chars().collect::<Vec<char>>();
    let mut rng = ChaCha20Rng::seed_from_u64(0xB17E_5EED);
    // Fisher-Yates with the seeded generator.
    for i in (1..shuffled.len()).rev() {
        let j = rng.random_range(0..=i);
        shuffled.swap(i, j);
    }
    push(
        texts,
        "all_bytes",
        "bytes_latin1_shuffled",
        shuffled.into_iter().collect::<String>(),
    );
    for block in 0..4 {
        let text: String = (block * 64..block * 64 + 64)
            .filter_map(|b| char::from_u32(b as u32))
            .collect();
        push(
            texts,
            "all_bytes",
            &format!("bytes_latin1_block_{block}"),
            text,
        );
    }
    push(
        texts,
        "all_bytes",
        "bytes_3byte_sample",
        (0x0800u32..=0xFFFF)
            .step_by(401)
            .filter_map(char::from_u32)
            .collect::<String>(),
    );
    push(
        texts,
        "all_bytes",
        "bytes_4byte_sample",
        (0x10000u32..=0x10FFFF)
            .step_by(70_001)
            .filter_map(char::from_u32)
            .collect::<String>(),
    );
    push(
        texts,
        "all_bytes",
        "bytes_utf8_boundaries",
        "\u{7f}\u{80}\u{7ff}\u{800}\u{ffff}\u{10000}\u{10ffff}",
    );
}

fn repetition(texts: &mut Vec<Text>) {
    push(texts, "repetition", "rep_leopard_10", "leopard".repeat(10));
    push(texts, "repetition", "rep_leopard_10_spaced", "leopard ".repeat(10));
    push(texts, "repetition", "rep_a_1000", "a".repeat(1000));
    push(texts, "repetition", "rep_the_300", " the".repeat(300));
    push(texts, "repetition", "rep_ab_space_200", "ab ".repeat(200));
    push(texts, "repetition", "rep_ri_50", "日".repeat(50));
    push(
        texts,
        "repetition",
        "rep_sentence_20",
        "The quick brown fox jumps over the lazy dog. ".repeat(20),
    );
}

const ASCII_ALPHABET: &str = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \t\n.,!?-'\"()[]{}:;/\\_@#$%&*+=<>|~`^";

fn random_string(rng: &mut ChaCha20Rng, len: usize, mut next_char: impl FnMut(&mut ChaCha20Rng) -> char) -> String {
    (0..len).map(|_| next_char(rng)).collect()
}

fn random_from(rng: &mut ChaCha20Rng, alphabet: &str) -> char {
    let chars: Vec<char> = alphabet.chars().collect();
    chars[rng.random_range(0..chars.len())]
}

fn random_texts(texts: &mut Vec<Text>) {
    const PER_FAMILY: usize = 16;
    let mut rng = ChaCha20Rng::seed_from_u64(0xC0A9_0001);

    for index in 0..PER_FAMILY {
        let len = 1 + rng.random_range(0..240);
        let text = random_string(&mut rng, len, |rng| random_from(rng, ASCII_ALPHABET));
        push(texts, "random_ascii", &format!("rnd_ascii_{index}"), text);
    }
    for index in 0..PER_FAMILY {
        let len = 1 + rng.random_range(0..200);
        let text = random_string(&mut rng, len, |rng| {
            char::from_u32(rng.random_range(0x20..=0xFF)).unwrap()
        });
        push(texts, "random_latin1", &format!("rnd_latin1_{index}"), text);
    }
    for index in 0..PER_FAMILY {
        let len = 1 + rng.random_range(0..160);
        let text = random_string(&mut rng, len, |rng| loop {
            let c = rng.random_range(0..=0xFFFF);
            if !(0xD800..=0xDFFF).contains(&c) {
                break char::from_u32(c).unwrap();
            }
        });
        push(texts, "random_bmp", &format!("rnd_bmp_{index}"), text);
    }
    for index in 0..PER_FAMILY {
        let len = 1 + rng.random_range(0..80);
        let text = random_string(&mut rng, len, |rng| match rng.random_range(0..8) {
            0 => char::from_u32(rng.random_range(0x4E00..=0x9FFF)).unwrap(),
            1 => char::from_u32(rng.random_range(0x3040..=0x30FF)).unwrap(),
            2 => char::from_u32(rng.random_range(0xAC00..=0xD7AF)).unwrap(),
            3 => char::from_u32(rng.random_range(0x3000..=0x303F)).unwrap(),
            4..=5 => ' ',
            6 => random_from(rng, "abcdefghijklmnopqrstuvwxyz"),
            _ => random_from(rng, "0123456789.,!?"),
        });
        push(texts, "random_cjk", &format!("rnd_cjk_{index}"), text);
    }
    for index in 0..PER_FAMILY {
        let len = 1 + rng.random_range(0..60);
        let text = random_string(&mut rng, len, |rng| match rng.random_range(0..8) {
            0..=3 => char::from_u32(rng.random_range(0x1F300..=0x1FAFF)).unwrap(),
            4 => char::from_u32(rng.random_range(0x2600..=0x27BF)).unwrap(),
            5 => '\u{fe0f}',
            6 => '\u{200d}',
            _ => random_from(rng, "abcdefghijklmnopqrstuvwxyz !"),
        });
        push(texts, "random_emoji", &format!("rnd_emoji_{index}"), text);
    }
    for index in 0..PER_FAMILY {
        let len = 1 + rng.random_range(0..120);
        let text = random_string(&mut rng, len, |rng| match rng.random_range(0..6) {
            0..=1 => char::from_u32(rng.random_range(0x300..=0x36F)).unwrap(),
            2 => char::from_u32(rng.random_range(0x1AB0..=0x1AFF)).unwrap(),
            3 => char::from_u32(rng.random_range(0x20D0..=0x20FF)).unwrap(),
            _ => random_from(rng, "abcdefghijklmnopqrstuvwxyz"),
        });
        push(
            texts,
            "random_combining",
            &format!("rnd_combining_{index}"),
            text,
        );
    }
    for index in 0..PER_FAMILY {
        let words = 1 + rng.random_range(0..20);
        let mut text = String::new();
        for word in 0..words {
            if word > 0 {
                text.push(match rng.random_range(0..13) {
                    0 => ' ',
                    1 => '\t',
                    2 => '\n',
                    3 => '\r',
                    4 => '\u{b}',
                    5 => '\u{c}',
                    6 => '\u{a0}',
                    7 => char::from_u32(0x2000 + rng.random_range(0..=10)).unwrap(),
                    8 => '\u{2028}',
                    9 => '\u{2029}',
                    10 => '\u{3000}',
                    11 => '\u{feff}',
                    _ => ' ',
                });
            }
            let len = 1 + rng.random_range(0..8);
            text.extend(
                (0..len).map(|_| random_from(&mut rng, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")),
            );
        }
        push(
            texts,
            "random_whitespace",
            &format!("rnd_whitespace_{index}"),
            text,
        );
    }
}
