# First push (commands only; not executed)
Run inside this staging directory after authorship/citation review and explicit publication approval.
No license is assigned by these commands. Decide licensing separately with the rights holders.
First inspect the remote:
~~~text
git ls-remote https://github.com/judaru06/four-channel-iq-doa-code.git
~~~
If it lists refs, stop and inspect the existing history before integrating it. Do not force-push.
For an empty remote and a staging directory without a .git folder:
~~~text
git init -b main
git remote add origin https://github.com/judaru06/four-channel-iq-doa-code.git
git add .gitignore README.md requirements.txt CITATION.cff src metadata splits examples tests
git diff --cached --stat
git diff --cached
git commit -m "Add reproducible scientific code for the four-channel IQ dataset"
git push -u origin main
~~~
Use your own configured Git identity and authentication. Never store a token in this directory.
Review the staged list before commit. Do not upload waveform directories, trained models or generated outputs.
