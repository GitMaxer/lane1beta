# Deliberately literal contrast, not claims about semantic equivalence.
PAIRS=(
 ('leading spaces','    item = blue','item = blue'),
 ('leading tab','\titem = blue','item = blue'),
 ('trailing spaces','item = blue  ','item = blue'),
 ('terminal newline','item = blue\n','item = blue'),
 ('leading newline','\nitem = blue','item = blue'),
 ('leading ideographic','\u3000項目 青','項目 青'),
 ('trailing NBSP','résultat noir\u00a0','résultat noir'),
 ('blank indentation','  \nrecord alpha','\nrecord alpha'),
 ('internal indentation','if ready:\n    item = blue\n    queue = red','if ready:\n    item = blue\nqueue = red'),
 ('tab delimiter','record\talpha\tbeta','record alpha beta'),
 ('CSV whitespace','record, alpha, beta','record,alpha,beta'),
 ('line delimiter','record alpha\nrecord beta','record alpha record beta'),
 ('blank line','record alpha\n\nrecord beta','record alpha\nrecord beta'),
 ('CRLF','record alpha\r\nrecord beta','record alpha\nrecord beta'),
 ('markdown list','  - record alpha\n  - record beta','- record alpha\n- record beta'),
 ('position of spaces','record  alpha beta','record alpha  beta'),
 ('unicode whitespace','record\u2003alpha beta','record alpha beta'),
 ('punctuation','record alpha:beta','record alpha;beta'),
 ('repeat delimiter','record alpha||beta','record alpha|beta'),
 ('Arabic tab','سجل\tألف باء','سجل ألف باء'),
)
PLAIN=(('plain padding','  archive item blue  ','archive item blue'),('plain newline','\nhello archive record\n','hello archive record'),('plain lexical','archive blue item','archive red item'))
