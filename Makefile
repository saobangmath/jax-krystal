.PHONY: test

# Run all tests under tests/
test:
	PYTHONPATH=src python -m pytest tests/ -q

delete_branch: 
	echo "Deleting branch $(BRANCH)"
	git branch -D $(BRANCH)
	git push origin --delete $(BRANCH)	

start_venv: 
	source .venv/bin/activate