from examples.earnings21.download import to_text

TABLE = """token|speaker|ts|endTs|punctuation|case|tags|wer_tags
Good|0||||UC|[]|[]
morning|0|||,|LC|[]|[]
everyone|0|||.|LC|[]|[]
Thank|1||||UC|[]|[]
you|1|||.|LC|[]|[]
<inaudible>|1|||.|LC|[]|[]
"Yes|0||||UC|[]|[]
"""


def test_transcript_table_becomes_plain_text():
    assert to_text(TABLE) == 'Good morning, everyone.\n\nThank you. <inaudible>.\n\n"Yes\n'


def test_table_of_the_second_dataset_has_an_extra_column():
    table = """token|speaker|ts|endTs|punctuation|prepunctuation|case|tags
He|0|||,||UC|[]
said|0|||:||LC|[]
yes|0|||."|"|LC|[]
"""
    assert to_text(table) == 'He, said: "yes."\n'
