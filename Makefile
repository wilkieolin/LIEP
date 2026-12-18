# LIEP reproduction. Inside the image the working directory is the repo; on a host, see README (Setup without Docker).
IMAGE ?= liep
# run as the calling user, so files written into the checkout stay theirs
DOCKER_RUN = docker run --rm --user $$(id -u):$$(id -g) -e HOME=/tmp -v $(CURDIR):/opt/liep -w /opt/liep

.PHONY: figures tables smoke image sif docker-figures docker-smoke lean

figures:            ## tier 1: summaries -> figure data -> Figs 7-9 and the tables (CPU, minutes), compared with the shipped versions
	scripts/figures.sh

tables:             ## print Table 1, Supplementary Table S4 and the Fig S5 values from the shipped results
	python3 scripts/tables.py

smoke:              ## tier 2: one cheap run per figure family (fig6a grid; one Fig 7 cell on GPU; the LR controls on CPU)
	scripts/run_jobs.sh jobs/fig6a.txt
	scripts/run_jobs.sh -P 2 -g "run.jl lr " jobs/fig6c.txt
	scripts/run_jobs.sh -g "gaussian 7 1$$" jobs/fig7_2_damage.txt

image:              ## build the Docker image (needs the submodule: git submodule update --init)
	docker build -f docker/Dockerfile -t $(IMAGE) .

sif: image          ## Apptainer image for HPC hosts
	docker save $(IMAGE) -o liep.tar && apptainer build liep.sif docker/apptainer.def

docker-figures:
	$(DOCKER_RUN) $(IMAGE) make figures

docker-smoke:
	$(DOCKER_RUN) --gpus all $(IMAGE) make smoke

lean:               ## build the Lean check of Supplementary Proof A (needs elan; downloads the Mathlib cache)
	cd lean && lake exe cache get && lake build
