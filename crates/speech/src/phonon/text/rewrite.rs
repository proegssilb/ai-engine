//! The word rules of `xn-ptts` `preprocess::rewrite` for English: everything
//! but phone numbers, times and dates, with the readings fixed where upstream
//! gets them wrong. From Ollama's `rewrite.go`; see [`super`] and
//! [`super::normalize`] for the licenses.

use super::normalize::Appender;

/// Runs the rules over the words of `text`. A few readings claim several
/// words; otherwise the first rule that claims a word wins, and the symbols of
/// a word no rule claims are spelled out or dropped.
pub(super) fn rewrite_text(text: &str) -> String {
    let words: Vec<&str> = text.split(' ').collect();
    let mut out: Vec<String> = Vec::with_capacity(words.len());
    let mut i = 0;
    while i < words.len() {
        if let Some((s, n)) = rewrite_span(&words[i..]) {
            out.push(s);
            i += n;
            continue;
        }
        let s = read_word(words[i]);
        if !s.is_empty() {
            out.push(s);
        }
        i += 1;
    }
    out.join(" ")
}

fn read_word(word: &str) -> String {
    rewrite_word(word).unwrap_or_else(|| spell_symbols(word))
}

/// The readings that need their neighbours: "$2 million", "1 1/2", an
/// abbreviation that ends a sentence, and runs of digit groups ("+44 20 7946
/// 0958"). With the number of words used.
fn rewrite_span(words: &[&str]) -> Option<(String, usize)> {
    scaled_amount(words)
        .map(|s| (s, 2))
        .or_else(|| mixed_number(words).map(|s| (s, 2)))
        .or_else(|| sentence_end(words).map(|s| (s, 1)))
        .or_else(|| digit_run(words))
}

pub(super) fn rewrite_word(word: &str) -> Option<String> {
    let rules: [fn(&str) -> Option<String>; 9] = [
        numbers,
        currency,
        ranges,
        fraction,
        dashed_digits,
        emails,
        urls,
        abbreviations,
        elongations,
    ];
    rules.iter().find_map(|rule| rule(word))
}

/// The sentence punctuation a rule carries through at the end of a word.
const PUNCTUATION: [char; 6] = ['!', '?', '.', ':', ',', ';'];

fn is_punctuation(c: char) -> bool {
    PUNCTUATION.contains(&c) || c == '…'
}

fn split_suffix(word: &str) -> (&str, &str) {
    word.split_at(word.trim_end_matches(is_punctuation).len())
}

/// Whether `rest` is only trailing punctuation; anything else means the rule
/// did not read the whole word.
fn is_suffix(rest: &str) -> bool {
    rest.chars().all(is_punctuation)
}

fn all_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

const DIGIT_NAMES: [&str; 10] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
];

/// `s` digit by digit, dropping dashes: "007" is "zero zero seven".
fn spell(s: &str) -> String {
    s.chars()
        .filter(|&c| c != '-')
        .map(|c| match c.to_digit(10) {
            Some(d) => DIGIT_NAMES[d as usize].to_string(),
            None => c.to_string(),
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// A two-letter label of an address as an abbreviation reads, "fr" as "F-R",
/// and "www" as "W-W-W". Anything else is read as a word.
fn spell_short(word: &str) -> String {
    match word.as_bytes() {
        _ if word == "www" || word == "WWW" => "W-W-W".into(),
        [a, b] if a.is_ascii() && b.is_ascii() => format!(
            "{}-{}",
            char::from(a.to_ascii_uppercase()),
            char::from(b.to_ascii_uppercase())
        ),
        _ => word.into(),
    }
}

/// Large numbers with their scale words: "1,234.56" is "1 thousand 234 point
/// 56". Values under a thousand stay digits, as do the years 1900 to 2099, and
/// earlier years are read as years are: "1492" is "14 92". A leading zero
/// marks a code read digit by digit, and "20-25" is a range.
fn numbers(word: &str) -> Option<String> {
    let (body, end) = split_suffix(word);
    if body.len() >= 2 && body.starts_with('0') && all_digits(body) {
        return Some(spell(body) + end);
    }
    if body.len() == 4 && all_digits(body) && body < "1900" {
        return Some(year_style(body) + end);
    }
    if let Some((from, to)) = body.split_once('-')
        && is_range(from, to)
    {
        return Some(format!("{from} to {to}{end}"));
    }
    if let Some((s, suffix)) = number_words(word) {
        return Some(s + suffix);
    }
    // "7,000-ton", "20-year-old"
    let (head, tail) = word.split_at(word.find('-')?);
    if !tail[1..].starts_with(char::is_alphabetic) {
        return None;
    }
    match number_words(head) {
        Some((s, "")) => Some(s + tail),
        _ => None,
    }
}

/// Four digits as a year is read: "1492" is "14 92", "1805" "18 oh 5", "1500"
/// "15 hundred" and "1000" "1 thousand".
fn year_style(s: &str) -> String {
    let (century, rest) = s.split_at(2);
    if &s[1..] == "000" {
        format!("{} thousand", &s[..1])
    } else if rest == "00" {
        format!("{century} hundred")
    } else if let Some(year) = rest.strip_prefix('0') {
        format!("{century} oh {year}")
    } else {
        format!("{century} {rest}")
    }
}

/// Numbers of up to three digits going up, or years. Going down, "10-5" is
/// more likely a score.
fn is_range(from: &str, to: &str) -> bool {
    let small = |s: &str| s.len() <= 3 && all_digits(s) && (!s.starts_with('0') || s == "0");
    let year =
        |s: &str| s.len() == 4 && all_digits(s) && (s.starts_with('1') || s.starts_with("20"));
    if small(from) && small(to) {
        return from.parse::<u32>().ok() < to.parse::<u32>().ok();
    }
    match (from.len(), to.len()) {
        (4, 4) => year(from) && year(to) && from < to,
        (4, 2) => year(from) && all_digits(to) && &from[2..] < to,
        _ => false,
    }
}

/// `word` as a number, with the trailing punctuation it carries through kept
/// apart so that an amount can put its currency between.
fn number_words(word: &str) -> Option<(String, &str)> {
    if let [b'0', d, ..] = word.as_bytes()
        && d.is_ascii_digit()
    {
        return None;
    }
    let (negative, rest) = match word.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, word),
    };
    let end = rest
        .find(|c: char| !c.is_ascii_digit() && c != ',')
        .unwrap_or(rest.len());
    let whole = rest[..end].trim_end_matches(',');
    if whole.is_empty() {
        return None;
    }
    let mut rest = &rest[whole.len()..];
    let mut decimal = "";
    if let Some(after) = rest.strip_prefix('.')
        && let Some((d, after)) = run_of(after, |c| c.is_ascii_digit())
    {
        (decimal, rest) = (d, after);
    }
    if !is_suffix(rest) {
        return None;
    }
    let value: u64 = whole
        .replace(',', "")
        .parse()
        .ok()
        .filter(|&v| v < 1_000_000_000_000)?;
    let mut s = value.to_string();
    // A year is never written with thousands commas.
    if value >= 1000 && (!(1900..2100).contains(&value) || whole.contains(',')) {
        let mut parts = Vec::new();
        for (n, name) in [
            (1_000_000_000, "billion"),
            (1_000_000, "million"),
            (1000, "thousand"),
        ] {
            let group = value / n % 1000;
            if group > 0 {
                parts.push(format!("{group} {name}"));
            }
        }
        if !value.is_multiple_of(1000) {
            parts.push((value % 1000).to_string());
        }
        s = parts.join(" ");
    }
    if !decimal.is_empty() {
        s = format!("{s} point {decimal}");
    }
    if negative {
        s = format!("minus {s}");
    }
    Some((s, rest))
}

/// Groups of digits, each a word of its own, digit by digit, as phone and card
/// numbers are read. A run needs a leading "+" or zero, or three or more
/// groups, not all years, with one of four digits or more, so that "21 17 14"
/// stays a list of numbers.
fn digit_run(words: &[&str]) -> Option<(String, usize)> {
    let group = |s: &str| {
        (1..=8).contains(&s.len())
            && s.bytes()
                .all(|b| b.is_ascii_digit() || b.is_ascii_uppercase())
            && s.bytes().any(|b| b.is_ascii_digit())
    };
    let plus = words.first()?.starts_with('+');
    let mut bodies: Vec<&str> = Vec::new();
    let mut end = "";
    for word in words {
        let (mut body, suffix) = split_suffix(word);
        if bodies.is_empty() && plus {
            body = body.strip_prefix('+')?;
        }
        if !group(body) {
            break;
        }
        bodies.push(body);
        if !suffix.is_empty() {
            end = suffix;
            break;
        }
    }
    let years = bodies
        .iter()
        .all(|b| b.len() == 4 && (b.starts_with("19") || b.starts_with("20")));
    let zero = bodies.iter().any(|b| b.starts_with('0'));
    let long = bodies.iter().any(|b| b.len() >= 4);
    if !(bodies.len() >= 2 && (plus || zero)) && !(bodies.len() >= 3 && !years && long) {
        return None;
    }
    let spelled: Vec<String> = bodies.iter().map(|b| spell(b)).collect();
    let mut s = spelled.join(", ");
    if plus {
        s = format!("plus {s}");
    }
    Some((s + end, bodies.len()))
}

pub(super) struct Money {
    one: &'static str,
    many: &'static str,
    /// The hundredth, one and many; empty for none.
    sub: (&'static str, &'static str),
}

pub(super) fn currency_of(c: char) -> Option<Money> {
    let (one, many, sub) = match c {
        '$' => ("dollar", "dollars", ("cent", "cents")),
        '€' => ("euro", "euros", ("cent", "cents")),
        '£' => ("pound", "pounds", ("penny", "pence")),
        '¥' => ("yen", "yen", ("", "")),
        '¢' => ("cent", "cents", ("", "")),
        _ => return None,
    };
    Some(Money { one, many, sub })
}

/// The short units after a slash that read as words: "$15/hr".
fn per_unit(unit: &str) -> &str {
    match unit {
        "h" | "hr" | "hrs" => "hour",
        "s" | "sec" => "second",
        "min" => "minute",
        "wk" => "week",
        "mo" => "month",
        "yr" => "year",
        _ => unit,
    }
}

/// An amount with its currency symbol before or after it: "$1,234.56" is "1
/// thousand 234 dollars and 56 cents", "30¢" is "30 cents", one unit is
/// singular, and "$20/month" is "20 dollars per month".
fn currency(word: &str) -> Option<String> {
    let (body, suffix) = split_suffix(word);
    if let Some((price, per)) = body.split_once('/') {
        let units: Option<Vec<&str>> = per
            .split('/')
            .map(|u| (!u.is_empty() && u.chars().all(char::is_alphabetic)).then(|| per_unit(u)))
            .collect();
        let units = units?.join(" per ");
        return Some(format!("{} per {units}{suffix}", currency(price)?));
    }
    // "-$500" reads as "$-500" does.
    if let Some(rest) = body.strip_prefix('-') {
        let mut chars = rest.chars();
        if let Some(c) = chars.next()
            && currency_of(c).is_some()
        {
            return currency(&format!("{c}-{}{suffix}", chars.as_str()));
        }
    }
    let (symbol, amount) = split_symbol(body)?;
    let money = currency_of(symbol)?;
    if let Some((number, scale)) = split_scale(amount) {
        return Some(with_scale(number, scale, symbol)? + suffix);
    }
    if let Some(s) = with_cents(amount, &money) {
        return Some(s + suffix);
    }
    let (s, _) = number_words(amount)?;
    let name = if s.strip_prefix("minus ").unwrap_or(&s) == "1" {
        money.one
    } else {
        money.many
    };
    Some(format!("{s} {name}{suffix}"))
}

fn split_symbol(word: &str) -> Option<(char, &str)> {
    let is_symbol = |c: &char| currency_of(*c).is_some();
    let mut chars = word.chars();
    if let Some(c) = chars.next().filter(is_symbol) {
        return Some((c, chars.as_str()));
    }
    let mut chars = word.chars();
    let c = chars.next_back().filter(is_symbol)?;
    Some((c, chars.as_str()))
}

/// Splits a scale off an amount: "3.2m" is 3.2 million.
fn split_scale(amount: &str) -> Option<(&str, &'static str)> {
    [
        ("thousand", "thousand"),
        ("million", "million"),
        ("billion", "billion"),
        ("trillion", "trillion"),
        ("bn", "billion"),
        ("BN", "billion"),
        ("mn", "million"),
        ("tn", "trillion"),
        ("k", "thousand"),
        ("K", "thousand"),
        ("m", "million"),
        ("M", "million"),
        ("b", "billion"),
        ("B", "billion"),
    ]
    .iter()
    .find_map(|&(suffix, scale)| {
        let number = amount.strip_suffix(suffix)?;
        number
            .ends_with(|c: char| c.is_ascii_digit())
            .then_some((number, scale))
    })
}

fn with_scale(amount: &str, scale: &str, symbol: char) -> Option<String> {
    match number_words(amount)? {
        (s, "") => Some(format!("{s} {scale} {}", currency_of(symbol)?.many)),
        _ => None,
    }
}

/// An amount followed by a scale word: "$2 million".
fn scaled_amount(words: &[&str]) -> Option<String> {
    let [amount, scale, ..] = words else {
        return None;
    };
    let (scale, suffix) = split_suffix(scale);
    let scale = scale.to_lowercase();
    let (symbol, amount) = split_symbol(amount)?;
    if !["thousand", "million", "billion", "trillion"].contains(&scale.as_str()) {
        return None;
    }
    Some(with_scale(amount, &scale, symbol)? + suffix)
}

/// A range of amounts, or of numbers with thousands commas: "$5-$10", "$5-10",
/// "$50-70k" and "5,000-10,000". Plain numbers are left to [`numbers`].
fn ranges(word: &str) -> Option<String> {
    let (body, suffix) = split_suffix(word);
    let (from, to) = body.split_once('-')?;
    if from.is_empty() || to.is_empty() {
        return None;
    }
    let plain = |s: &str| matches!(number_words(s), Some((_, "")));
    let words = |s: &str| number_words(s).map(|(s, _)| s).unwrap_or_default();
    let (mut from, mut to) = (from.to_string(), to.to_string());
    match (split_symbol(&from), split_symbol(&to)) {
        (None, None) => {
            if !body.contains(',') || !plain(&from) || !plain(&to) {
                return None;
            }
            return Some(format!("{} to {}{suffix}", words(&from), words(&to)));
        }
        // "$5-10" reads as "$5-$10".
        (Some((symbol, _)), None) if plain(&to) => to = format!("{symbol}{to}"),
        (None, Some((symbol, _))) if plain(&from) => from = format!("{symbol}{from}"),
        (Some((symbol, amount)), None) => {
            let (number, scale) = split_scale(&to)?;
            if !plain(number) {
                return None;
            }
            if plain(amount) {
                // "$50-70k" is "50 to 70 thousand dollars".
                return Some(format!(
                    "{} to {} {scale} {}{suffix}",
                    words(amount),
                    words(number),
                    currency_of(symbol)?.many
                ));
            }
            to = format!("{symbol}{to}");
        }
        (None, Some(_)) => return None,
        (Some(_), Some(_)) => {}
    }
    Some(format!(
        "{} to {}{suffix}",
        currency(&from)?,
        currency(&to)?
    ))
}

/// An amount with exactly two decimals as units and cents: "$4.59" is "4
/// dollars and 59 cents". A currency without a subunit keeps the plain reading.
fn with_cents(amount: &str, money: &Money) -> Option<String> {
    let (one, many) = money.sub;
    if many.is_empty() {
        return None;
    }
    let (whole, cents) = amount.rsplit_once('.')?;
    let grouped = whole.split(',').enumerate().all(|(i, group)| {
        all_digits(group) && (i == 0 && group.len() <= 3 || i > 0 && group.len() == 3)
    });
    if !all_digits(whole) && !grouped || cents.len() != 2 || !all_digits(cents) {
        return None;
    }
    let (whole, _) = number_words(whole)?;
    let units = format!(
        "{whole} {}",
        if whole == "1" { money.one } else { money.many }
    );
    if cents == "00" {
        return Some(units);
    }
    // "05" is read "5".
    let cents = cents.strip_prefix('0').unwrap_or(cents);
    let sub = if cents == "1" { one } else { many };
    Some(if whole == "0" {
        format!("{cents} {sub}")
    } else {
        format!("{units} and {cents} {sub}")
    })
}

/// Digits with two or more '-' or '_' separators, such as phone, card or ISBN
/// numbers: groups of up to three digits as numbers, longer ones digit by
/// digit, and underscores spoken. Dates are left alone.
fn dashed_digits(word: &str) -> Option<String> {
    let (body, suffix) = split_suffix(word);
    let separator = |c: char| c == '-' || c == '_';
    if !body.chars().all(|c| c.is_ascii_digit() || separator(c))
        || body.chars().filter(|&c| separator(c)).count() < 2
    {
        return None;
    }
    let groups: Vec<&str> = body.split(separator).collect();
    if groups.iter().any(|g| g.is_empty()) {
        return None;
    }
    if !body.contains('_')
        && let [a, b, c] = groups[..]
        && (a.len() == 4 && day_month(b, c) || (c.len() == 4 || c.len() == 2) && day_month(a, b))
    {
        return None;
    }
    let mut underscored = body.chars().filter(|&c| separator(c)).map(|c| c == '_');
    let mut words: Vec<&str> = Vec::new();
    for g in groups {
        if g.len() >= 4 {
            words.extend((0..g.len()).map(|i| &g[i..i + 1]));
        } else {
            words.push(g);
        }
        if underscored.next() == Some(true) {
            words.push("underscore");
        }
    }
    Some(words.join(" ") + suffix)
}

/// A fraction up to tenths in words: "3/4" is "3 quarters". Other numbers split
/// by slashes, as in dates and "50/50", the model reads itself.
fn fraction(word: &str) -> Option<String> {
    let (body, suffix) = split_suffix(word);
    let (a, b) = body.split_once('/')?;
    if !all_digits(a) || !all_digits(b) {
        return None;
    }
    let number = |s: &str| s.parse::<u64>().unwrap_or(u64::MAX);
    let (n, d) = (number(a), number(b));
    if n < 1 || n >= d || d > 10 {
        return None;
    }
    let names = [
        "half", "third", "quarter", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
    ];
    let name = names[d as usize - 2];
    let name = match (n, name) {
        (1, _) => name.to_string(),
        (_, "half") => "halves".to_string(),
        _ => format!("{name}s"),
    };
    Some(format!("{a} {name}{suffix}"))
}

/// A whole number and a fraction: "1 1/2" is "1 and 1 half".
fn mixed_number(words: &[&str]) -> Option<String> {
    let [whole, part, ..] = words else {
        return None;
    };
    if !all_digits(whole) {
        return None;
    }
    Some(format!("{whole} and {}", fraction(part)?))
}

/// Whether `x` and `y` are a day and month, in either order.
fn day_month(x: &str, y: &str) -> bool {
    if x.len() > 2 || y.len() > 2 {
        return false;
    }
    let (Ok(a), Ok(b)) = (x.parse::<u32>(), y.parse::<u32>()) else {
        return false;
    };
    (1..=31).contains(&a) && (1..=12).contains(&b) || (1..=12).contains(&a) && (1..=31).contains(&b)
}

/// An email address with its separators spoken and a two-letter top-level
/// domain spelled out: "a.b@gra-dium.fr" is "a dot b at gra dash dium dot F-R".
fn emails(word: &str) -> Option<String> {
    let (user, rest) = word.split_once('@')?;
    if user.is_empty()
        || !user
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_.+".contains(c))
    {
        return None;
    }
    let (domains, rest) = labels(rest, |c| c.is_ascii_alphanumeric() || c == '-');
    let (tld, domains) = domains.split_last()?;
    if domains.is_empty() || !is_suffix(rest) {
        return None;
    }
    let mut words = Vec::new();
    spoken_parts(user, &mut words, |c| match c {
        '-' => Some("dash"),
        '.' => Some("dot"),
        '+' => Some("plus"),
        '_' => Some("underscore"),
        _ => None,
    });
    words.push("at");
    for (i, label) in domains.iter().enumerate() {
        if i > 0 {
            words.push("dot");
        }
        spoken_parts(label, &mut words, |c| (c == '-').then_some("dash"));
    }
    Some(format!(
        "{} dot {}{rest}",
        words.join(" "),
        spell_short(tld)
    ))
}

/// The '.'-separated runs of characters `keep` accepts that `s` starts with,
/// and what follows them.
fn labels(mut s: &str, keep: fn(char) -> bool) -> (Vec<&str>, &str) {
    let mut out = Vec::new();
    loop {
        let Some((label, rest)) = run_of(s, keep) else {
            return (out, s);
        };
        out.push(label);
        match rest.strip_prefix('.') {
            Some(next) if run_of(next, keep).is_some() => s = next,
            _ => return (out, rest),
        }
    }
}

fn spoken_parts<'a>(
    part: &'a str,
    words: &mut Vec<&'a str>,
    spoken: impl Fn(char) -> Option<&'static str>,
) {
    let mut start = 0;
    for (i, c) in part.char_indices() {
        let Some(word) = spoken(c) else {
            continue;
        };
        if start < i {
            words.push(&part[start..i]);
        }
        words.push(word);
        start = i + c.len_utf8();
    }
    if start < part.len() {
        words.push(&part[start..]);
    }
}

/// The run of characters `keep` accepts that `s` starts with, if any, and the
/// rest.
fn run_of(s: &str, keep: impl Fn(char) -> bool) -> Option<(&str, &str)> {
    let n = s.find(|c| !keep(c)).unwrap_or(s.len());
    (n > 0).then(|| s.split_at(n))
}

/// A web address, with an optional scheme and path, with its separators
/// spoken. Its last label must be two or more ASCII letters, and one in mixed
/// case ("it.Now") is a sentence that lost its space unless a scheme or "www."
/// says otherwise.
fn urls(word: &str) -> Option<String> {
    let mut words: Vec<String> = Vec::new();
    let mut rest = word;
    for (scheme, spoken) in [("https://", "H-T-T-P-S"), ("http://", "H-T-T-P")] {
        if let Some(after) = word.strip_prefix(scheme) {
            words.extend([spoken, "colon", "slash", "slash"].map(String::from));
            rest = after;
            break;
        }
    }
    fn is_label(c: char) -> bool {
        c.is_alphanumeric() || c == '-'
    }
    let (domains, mut rest) = labels(rest, is_label);
    let mut path = "";
    if rest.starts_with('/')
        && let Some((run, _)) = run_of(rest, |c| is_label(c) || "/._".contains(c))
    {
        // A period that ends the sentence is not part of the path.
        path = run.trim_end_matches('.');
        rest = &rest[path.len()..];
    }
    let tld = *domains.last()?;
    if domains.len() < 2 || !is_suffix(rest) || !ascii_word(tld) {
        return None;
    }
    if tld != tld.to_lowercase()
        && tld != tld.to_uppercase()
        && words.is_empty()
        && !domains[0].eq_ignore_ascii_case("www")
    {
        return None;
    }
    for (i, label) in domains.iter().enumerate() {
        if i > 0 {
            words.push("dot".into());
        }
        address_words(label, &mut words);
    }
    if !path.is_empty() {
        address_words(path, &mut words);
    }
    Some(words.join(" ") + rest)
}

/// `part` with its separators and digits spoken. Only a part with none of
/// them, such as "fr" or "www", can be spelled out.
fn address_words(part: &str, words: &mut Vec<String>) {
    let mut start = 0;
    for (i, c) in part.char_indices() {
        let word = match c {
            '-' => "dash",
            '/' => "slash",
            '.' => "dot",
            '_' => "underscore",
            '0'..='9' => &part[i..i + 1],
            _ => continue,
        };
        if start < i {
            words.push(part[start..i].into());
        }
        words.push(word.into());
        start = i + 1;
    }
    if start == 0 {
        words.push(spell_short(part));
    } else if start < part.len() {
        words.push(part[start..].into());
    }
}

/// Two or more ASCII letters, as in "fr" and "md".
fn ascii_word(s: &str) -> bool {
    s.len() >= 2 && s.bytes().all(|b| b.is_ascii_alphabetic())
}

/// Abbreviations that come before a name or a number, so their period never
/// ends a sentence.
fn abbreviation_word(a: &str) -> Option<&'static str> {
    Some(match a {
        "Lt" | "Lt." => "Lieutenant",
        "Col." => "Colonel",
        "Sgt." | "Sgt" => "Sergeant",
        "Capt." => "Captain",
        "Cpl." => "Corporal",
        "Gen." => "General",
        "Adm." => "Admiral",
        "Sen." => "Senator",
        "Sens." => "Senators",
        "Rep." => "Representative",
        "Reps." => "Representatives",
        "Gov." => "Governor",
        "Pres." => "President",
        "Det." => "Detective",
        "Insp." => "Inspector",
        "Supt." => "Superintendent",
        "Ft." => "Fort",
        "Mt." => "Mount",
        "vol." => "volume",
        "Vol." => "Volume",
        "vs." => "versus",
        "w/" => "with",
        "W/" => "With",
        "w/o" => "without",
        "W/o" => "Without",
        "c/o" => "care of",
        "Ctrl" => "Control",
        "Cmd" => "Command",
        _ => return None,
    })
}

/// Abbreviations that can also end a sentence. "Jan." and "Sun." are left out:
/// they are more often a name or the Sun.
fn ending_word(a: &str) -> Option<&'static str> {
    Some(match a {
        "Feb." => "February",
        "Mar." => "March",
        "Apr." => "April",
        "Jun." => "June",
        "Jul." => "July",
        "Aug." => "August",
        "Sep." | "Sept." => "September",
        "Oct." => "October",
        "Nov." => "November",
        "Dec." => "December",
        "Mon." => "Monday",
        "Tue." | "Tues." => "Tuesday",
        "Wed." => "Wednesday",
        "Thu." | "Thur." | "Thurs." => "Thursday",
        "Fri." => "Friday",
        "Sat." => "Saturday",
        "ed." => "edition",
        "approx." => "approximately",
        "Approx." => "Approximately",
        "dept." => "department",
        "Dept." => "Department",
        _ => return None,
    })
}

fn abbreviations(word: &str) -> Option<String> {
    let (body, mut suffix) = split_suffix(word);
    let mut abbreviation = body;
    if let Some(rest) = suffix.strip_prefix('.') {
        (abbreviation, suffix) = (&word[..body.len() + 1], rest);
    }
    let full = abbreviation_word(abbreviation).or_else(|| ending_word(abbreviation))?;
    Some(format!("{full}{suffix}"))
}

/// The period of an abbreviation that ends a sentence: "in Dec. Then" is "in
/// December. Then", while "Dec. 5" and "Mon. Oct. 5" are dates.
fn sentence_end(words: &[&str]) -> Option<String> {
    let [first, next, ..] = words else {
        return None;
    };
    let full = ending_word(first)?;
    // what the names of months and days start with
    let calendar = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec Mon Tue Wed Thu Fri Sat Sun";
    if !next.starts_with(char::is_uppercase)
        || next
            .get(..3)
            .is_some_and(|p| calendar.split(' ').any(|n| n == p))
    {
        return None;
    }
    Some(format!("{full}."))
}

/// A stretched word, shortened as upstream does: "sooo" is "so". A run of
/// three or more of a vowel, 'h', 'w' or 'y' becomes one letter; "Zzz", "Brrr"
/// and words in capitals are left alone.
fn elongations(word: &str) -> Option<String> {
    let (body, suffix) = split_suffix(word);
    if !ascii_word(body) || body == body.to_uppercase() {
        return None;
    }
    let mut out = String::new();
    let mut stretched = false;
    let bytes = body.as_bytes();
    for run in bytes.chunk_by(|a, b| a == b) {
        if run.len() >= 3 && b"aeiouyhwAEIOUYHW".contains(&run[0]) {
            out.push(char::from(run[0]));
            stretched = true;
        } else {
            out.extend(run.iter().map(|&b| char::from(b)));
        }
    }
    stretched.then(|| out + suffix)
}

/// Units that a slash reads "per" before: "km/h" is "km per hour".
pub(super) const SLASH_UNITS: &str = "km kg mg ml mL dL mol kJ kW kWh Hz min hr hrs sec ft lb lbs oz mi mph kph yd cm mm yr wk mo kcal rpm h s m g L hour minute second day week month year";

/// The slashes of a word: "km/h" is "km per hour" before a unit, and otherwise
/// they part words, "and/or" "and or". Slashes between numbers the model reads
/// itself.
fn split_slash(word: &str) -> Option<String> {
    let body = word.trim_end_matches(|c: char| c.is_ascii_punctuation() && c != '/');
    if !body.contains('/') || body.chars().all(|c| c.is_ascii_digit() || c == '/') {
        return None;
    }
    let parts: Vec<&str> = body.split('/').filter(|p| !p.is_empty()).collect();
    let tail = &word[body.len()..];
    if let [amount, unit] = parts[..]
        && SLASH_UNITS.split(' ').any(|u| u == unit)
    {
        return Some(format!("{amount} per {}{tail}", per_unit(unit)));
    }
    Some(parts.join(" ") + tail)
}

/// Spells out the '@', '+' and '_' of a word no rule claimed, reads its
/// slashes, and gives the pieces they leave their own turn at the rules.
fn spell_symbols(word: &str) -> String {
    if let Some(text) = split_slash(word) {
        return rewrite_each(&text);
    }
    if !word.contains(['@', '+', '_']) {
        return word.to_string();
    }
    let mut res = Appender::default();
    for c in word.chars() {
        match c {
            '@' => res.push_spoken("at"),
            '+' => res.push_spoken("plus"),
            '_' => res.push_spoken("underscore"),
            c => res.push(c),
        }
    }
    res.pop_space();
    rewrite_each(&res.buf.iter().collect::<String>())
}

fn rewrite_each(text: &str) -> String {
    text.split_whitespace()
        .map(read_word)
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}
