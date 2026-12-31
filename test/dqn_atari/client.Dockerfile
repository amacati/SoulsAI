FROM python:3.14-slim
WORKDIR /home
# Cache requirements install
COPY test/dqn_atari/requirements.txt /home/requirements.txt
RUN pip install -r /home/requirements.txt
RUN rm /home/requirements.txt
COPY . /home/SoulsAI
# Remove all secret files from the container
RUN find /home/SoulsAI -type f -name '*.secret' -delete
WORKDIR /home/SoulsAI
RUN pip install -e .

ENTRYPOINT ["python", "test/dqn_atari/launch_client.py"]