install:
	pip install -r requirements.txt

run:
	streamlit run main.py

rag:
	python rag.py

test:
	pytest test_main.py -v

graph:
	streamlit run graph.py