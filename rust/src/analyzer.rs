//----------------------------------------------------------------------
// 전문 검색 분석기 — 글을 찾을 수 있는 조각으로 나눈다
// - 한글 · 한자 · 가나 : 두 글자씩 겹쳐서 ('경조사비' → 경조 · 조사 · 사비)
//   => 조사가 붙어도('경조사비를') 앞쪽 조각이 맞으므로 형태소 사전이 필요 없다
// - 영문 · 숫자 : 낱말째. 'M드라이브' 처럼 붙은 글은 글자 종류가 바뀌는 곳에서 나눈다
// - 나누는 법을 바꾸면 VERSION 을 올린다 => 모든 문서가 다시 색인된다
//----------------------------------------------------------------------
use unicode_normalization::UnicodeNormalization;

pub const VERSION: &str = "bigram1";
const MAX_QUERY_TERMS: usize = 256; // 질문이 아주 길 때의 상한

#[derive(PartialEq, Clone, Copy)]
enum Kind {
    Cjk,
    Digit,
    Letter,
    Other,
}

fn kind_of(letter: char) -> Kind {
    let code = letter as u32;
    let is_cjk = (0xAC00..=0xD7A3).contains(&code)      // 한글
        || (0x3040..=0x30FF).contains(&code)            // 가나
        || (0x3400..=0x9FFF).contains(&code); // 한자
    if is_cjk {
        Kind::Cjk
    } else if letter.is_numeric() {
        Kind::Digit
    } else if letter.is_alphabetic() {
        Kind::Letter
    } else {
        Kind::Other
    }
}

// 같은 종류로 이어진 글자 묶음 하나를 조각으로
fn push_run(run: &[char], kind: Kind, terms: &mut Vec<String>) {
    if run.is_empty() || kind == Kind::Other {
        return;
    }
    if kind == Kind::Cjk && run.len() > 2 {
        for pair in run.windows(2) {
            terms.push(pair.iter().collect());
        }
    } else {
        terms.push(run.iter().collect());
    }
}

//------------------------------------------------------------------
// 글 → 조각 목록
// -in : text = '경조금 50만원'
// -out: ["경조", "조금", "50", "만원"]
//------------------------------------------------------------------
pub fn terms(text: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut run: Vec<char> = Vec::new();
    let mut run_kind = Kind::Other;
    // NFKC : 자모로 나뉜 한글(맥 파일 이름) · 전각 글자 · ㎡ 같은 기호를 같은 모양으로
    for letter in text.nfkc().flat_map(char::to_lowercase) {
        let kind = kind_of(letter);
        if kind != run_kind {
            push_run(&run, run_kind, &mut found);
            run.clear();
            run_kind = kind;
        }
        run.push(letter);
    }
    push_run(&run, run_kind, &mut found);
    found
}

// 색인할 글 (조각을 빈칸으로 이음)
pub fn index_text(text: &str) -> String {
    terms(text).join(" ")
}

//------------------------------------------------------------------
// 질문 → FTS5 검색식. 조각은 글자 · 숫자뿐이고 따옴표로 감싸므로 검색식 문법이 끼어들 수 없다
// -out: '"경조" OR "조금"' (찾을 조각이 없으면 '')
//------------------------------------------------------------------
pub fn match_query(question: &str) -> String {
    let quoted: Vec<String> = query_terms(question).iter().map(|term| format!("\"{term}\"")).collect();
    quoted.join(" OR ")
}

// 질문의 조각 (겹치는 것은 하나만)
pub fn query_terms(question: &str) -> Vec<String> {
    let mut unique: Vec<String> = Vec::new();
    for term in terms(question) {
        if !unique.contains(&term) {
            unique.push(term);
        }
        if unique.len() >= MAX_QUERY_TERMS {
            break;
        }
    }
    unique
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_korean_into_pairs() {
        assert_eq!(terms("경조금 50만원"), ["경조", "조금", "50", "만원"]);
        assert_eq!(terms("M드라이브 구조"), ["m", "드라", "라이", "이브", "구조"]);
    }

    #[test]
    fn same_terms_for_decomposed_korean() {
        let decomposed: String = "휴가규정".nfd().collect();
        assert_eq!(terms(&decomposed), terms("휴가규정"));
    }

    #[test]
    fn query_cannot_inject_syntax() {
        assert_eq!(match_query("휴가\" OR NEAR(* 휴가"), "\"휴가\" OR \"or\" OR \"near\"");
        assert_eq!(match_query("?!  ..."), "");
    }
}
