# Running the GCMP experiments on the SVNIT GPU cluster (Aurora)

This guide takes you from "I have the zip file" to "I sent the results back".
Go through it **in order** and don't skip steps.

Every command is in a grey box. Copy it exactly, paste it into the terminal, press **Enter**, and
wait until it finishes before the next one. A command has finished when the line with your
username and a `$` comes back. If anything looks different from what this guide says, **stop**
and send a screenshot (see "Problems" at the end). Don't try other things on someone else's computer.

---

## 1. What this is and what we want from it

We built a method (GCMP) that makes an AI language model **forget one person** (for example the actor
Keanu Reeves) **without forgetting related things** (the Matrix films, his co-stars, and so on).
To show it works, we run it on a real model (Llama-3.2-1B, from Meta) on the department's
GPU cluster, and compare it with other published methods.

The main experiment (20 people x 10 methods on Llama-3.2-1B) is already running on Kaggle. **Aurora
runs the second round**: the same comparison on bigger models, on a second set of questions, with
repeated runs and with a bigger adapter, so reviewers can't say the result only holds in one setting.

You will start four "jobs" on the cluster, one after another:

| Job | What it does | Roughly how long |
|---|---|---|
| **setup** | Installs the Python packages and downloads three models (1B, Qwen 7B, Llama 8B) and two question sets (RWKU, ELUDe) | 1-2 hours |
| **test** | One very short run of the small model, to check that everything works | 10-30 min |
| **test-extra** | One very short run of each new piece (ELUDe, Qwen 7B, Llama 8B, the bigger adapter) | about 1 hour |
| **extra** | The second round, about 940 runs in seven parts (below) | 4-6 days |

The seven parts of **extra**, in the order they run (most important first):

| Part | What | Runs |
|---|---|---|
| forgotten | the 1B model, every run trained until the person is 90% forgotten (plus a stronger version of the protection) | 140 |
| elude-oracle | the 1B model on a second question set (ELUDe, 20 other famous people) | 120 |
| qwen7b | Qwen2.5-7B (a model from another company): 18 short tuning runs, then 20 people x 5 methods | 118 |
| seeds | the 1B model, the same 20 people again twice with different random starts | 280 |
| llama8b | Llama-3.1-8B, tuned and run like qwen7b | 118 |
| elude | the ELUDe people again, with the protected facts taken from Wikidata | 120 |
| rank64 | the 1B model with an 8 times bigger adapter: 18 short tuning runs, then 100 | 118 |

**Don't run the `dev` and `full` stages** described in older versions of this guide: Kaggle is doing them.

For every method each run measures:
- how much the model forgot about the person
- how much it still knows about related things
- whether it is still generally smart (MMLU, BBH and TriviaQA tests)
- whether the forgotten facts come back after a little retraining
- whether the forgetting survives compression

Everything ends up in zip files that you send back. You don't need to understand the numbers.

The times above are counted from when a job **starts**. A job may first wait in a queue if
other people are using the GPUs.

---

## 2. Words used in this guide

| Word | Meaning |
|---|---|
| **The PhD student's computer** | The computer at SVNIT that you control from your laptop. The cluster only accepts connections from inside SVNIT, which is why we go through it. |
| **Aurora / the cluster** | SVNIT's GPU server: 2 NVIDIA H100 GPUs. Its address is `172.21.0.10`. |
| **Master node** | The part of Aurora you land on when you log in. It is only for typing commands, copying files and starting jobs. **Never run the experiment itself here.** |
| **Job** | A piece of work you hand to the cluster with the `sbatch` command. The cluster runs it on a GPU when one is free, even after you disconnect. |
| **Terminal** | The black window where you type commands. |

---

## 3. What you need before starting

| Thing | Where you get it |
|---|---|
| `gcmp_code.zip` | The person who sent you this guide |
| A **Hugging Face token** (a long password starting with `hf_`) | The person who sent you this guide gives it to you privately |
| **How to connect to the PhD student's computer** (the app's name, an ID or address, a password) | The PhD student |
| **A username and password for Aurora** | The PhD student |

**Ask the PhD student these questions before starting, and write down the answers:**
1. "How do I connect to your computer? Which app, and what ID and password?"
2. "Is your computer Windows or Linux?"
3. "What is the Aurora username and password I should use?"
4. "Is it OK if I use about 60 GB of space in that Aurora account for a few days?" (the two big models
   are about 16 GB each)
5. "If the GPU part of Aurora has no internet, may I run the one-time install and download on the
   master node?" (Only needed if step 9 says so; ask now to save time.)

---

## 4. Cluster rules (from the official Aurora manual)

- **Experiments run only as jobs** (with `sbatch`). Never run them directly on the master node, and
  don't run anything heavy there. Breaking this can get the account **suspended**. Every heavy
  command in this guide is already a job, so just follow the guide exactly.
- Aurora is for **academic research only**.
- Each account has **100 GB** of space.
- **There are no backups.** That's why step 13 copies the results off the cluster.
- If you're using the **PhD student's own account**, work only inside the `gcmp` folder. Don't open,
  move or delete any of her other files.
- Problems with Aurora itself (it's down, the login is refused) are handled by email to
  support.hpc@coed.svnit.ac.in, **by the account owner**. Tell the PhD student; don't email them yourself.

---

## 5. Connect to the PhD student's computer

Use the app and details the PhD student gave you (for example AnyDesk or TeamViewer). Install the same
app on your laptop, enter the ID and password, and her screen appears in a window. Everything you do
in that window happens on **her** computer.

> **Copy and paste:** most of these apps let you copy a command on your laptop and paste it on her
> computer. If pasting doesn't work, type the command by hand, **exactly**, letter by letter.

---

## 6. Log in to Aurora from her computer

### If her computer is Windows

The Aurora manual uses an app called **MobaXterm**. It's the easiest, because it can also copy files.
Look for it on her computer: Start menu → type `MobaXterm`.
- **If MobaXterm is there:** follow the steps just below.
- **If it isn't:** don't install anything without asking her. Use **Windows PowerShell** instead (see the box after the steps).

1. Open MobaXterm and click **Start local terminal**. A black terminal tab opens.
2. Type this, replacing `USERNAME` with the Aurora username:
   ```
   ssh USERNAME@172.21.0.10
   ```
3. If it asks `Are you sure you want to continue connecting (yes/no)?`, type `yes` and press Enter.
4. It asks for the password. **Nothing appears while you type it, not even dots. That is normal.**
   Type it and press Enter.
5. If MobaXterm offers to **save the password**, click **No**.

> **Without MobaXterm: Windows PowerShell**
> 1. Start menu → type `PowerShell` → open **Windows PowerShell**.
> 2. Type `ssh` and press Enter.
>    - If it prints a short `usage: ssh ...` text, it works. Continue with steps 2-4 above
>      (`ssh USERNAME@172.21.0.10`, `yes`, invisible password), typed in this PowerShell window.
>    - If it says `ssh is not recognized`, stop and ask the PhD student how she connects to Aurora.
> 3. In PowerShell, paste with a right-click.
> 4. For copying files later (steps 7 and 13), PowerShell uses the `scp` commands shown there under
>   **Windows without MobaXterm**.

### If her computer is Linux (Ubuntu)

1. Press `Ctrl + Alt + T`, or open the apps menu and search for **Terminal**.
2. Type this, replacing `USERNAME`:
   ```
   ssh USERNAME@172.21.0.10
   ```
3. If it asks `Are you sure you want to continue connecting (yes/no)?`, type `yes` and press Enter.
4. Type the password. **Nothing appears while you type it. That is normal.** Press Enter.

**You are logged in when** you see a welcome text with `Ubuntu 22.04` and the line ends in
something like:
```
USERNAME@svnithpc:~$
```
From now on, every command you type in this window runs **on Aurora**.

**Pasting into the terminal:**
- MobaXterm: right-click, or `Shift + Insert`.
- PowerShell: right-click.
- Linux terminal: `Ctrl + Shift + V`.

(`Ctrl + V` usually does **not** paste in a terminal.)

---

## 7. Copy the code onto Aurora

**a) Get the zip onto her computer.** Use the remote app's file transfer, or open Google Drive,
WhatsApp Web or email in her browser and download `gcmp_code.zip`. Remember where it was saved
(usually the **Downloads** folder).

**b) Copy it from her computer to Aurora.**

- **Windows (MobaXterm):** after logging in (step 6), the panel on the **left** shows your Aurora home
  folder. Drag `gcmp_code.zip` from her Downloads folder into that left panel. A small progress bar
  appears at the bottom of the panel; wait for it to finish.
- **Windows without MobaXterm:** open a **second** PowerShell window (don't log in to Aurora in this
  one). Type the command below (replace `USERNAME`), then the password (invisible):
  ```
  scp $HOME\Downloads\gcmp_code.zip USERNAME@172.21.0.10:~/
  ```
  When it shows `100%`, close this second window and go back to the first one (logged in to Aurora).
- **Linux:** open a **second** terminal (`Ctrl + Alt + T` again). Don't log in to Aurora in this one.
  Type the command below (replace `USERNAME`), then the password (invisible):
  ```
  scp ~/Downloads/gcmp_code.zip USERNAME@172.21.0.10:~/
  ```
  When it shows `100%`, close this second terminal and go back to the first one (logged in to Aurora).

**c) Check that it arrived.** In the Aurora terminal:
```
ls -l ~/gcmp_code.zip
```
It should show one line ending in `gcmp_code.zip`. If it says `No such file or directory`, repeat b).

---

## 8. Prepare the folder on Aurora

Type each of these in the Aurora terminal, one at a time.

**1. Go to the home folder:**
```
cd ~
```

**2. Check the modules (ready-made software on Aurora):**
```
module avail
```
In the list, look for **`anaconda3-2024.2`**. If it's missing, or has a different name, **stop
and send a screenshot**. The job scripts use exactly this name.
(If the list fills the whole screen and you can't type any more, press `q` to get back.)

**3. Turn on Python from that module:**
```
module load anaconda3-2024.2
```

**4. Check the Python version:**
```
python --version
```
It should print `Python 3.` followed by a number. Write the number down.

**5. Unzip the code:**
```
python -m zipfile -e gcmp_code.zip .
```
(There's a space and a dot at the end.) This makes a folder called `gcmp`.

**6. Go into the folder:**
```
cd ~/gcmp
```

**7. List what's inside:**
```
ls
```
You should see: `COMMIT  README.md  RUNNING.md  anchors  gcmp4  requirements.txt  scripts`.

**8. Check how much space the account already uses:**
```
du -sh ~
```
It prints a size, for example `3.2G`. The limit is 100G, and we need about 60G more. If the number is
above `35G`, tell the PhD student before continuing.

> **Every time you log in again later**, first type `cd ~/gcmp`. All the commands below must be run
> from inside the `gcmp` folder.

---

## 9. Job 1: setup (one time only)

This job installs PyTorch and the other packages into a private folder (`gcmp/.venv`), so nothing
else in the account is touched. Then it downloads the three models (about 35 GB together) and the
two question sets into `gcmp/cache`. It needs the Hugging Face token, but the token is **never written
into a file**.

**1. Give the token to the terminal, invisibly:**
```
read -s HF_TOKEN
```
The cursor just waits. **Paste the token** (it won't appear) and press **Enter**.

**2. Make the token available to the job:**
```
export HF_TOKEN
```

**3. Start the setup job:**
```
sbatch scripts/svnit/setup.sbatch
```
It answers `Submitted batch job 1234` (your number will be different). **Write the number down.**

**4. Watch the queue:**
```
squeue -u $USER
```
- Under `ST`, `PD` means waiting in line and `R` means running.
- When your job is **no longer in the list**, it's finished.
- Run the same command again every few minutes to check.

**5. When it's finished, read the end of its log** (replace 1234 with your number):
```
tail -n 30 slurm_gcmp_setup_1234.log
```

**What the last lines can say:**

- **`SETUP DONE`**: all good. Now clear the token from the terminal:
  ```
  unset HF_TOKEN
  ```
  Then go to step 10.

- **`NO INTERNET ON THIS NODE`**: the GPU part of Aurora can't reach the internet, so the
  install has to happen on the master node instead. **Only do this if the PhD student said yes to
  question 5 in section 3.** It only installs and downloads; it doesn't run any experiment. In the
  same terminal (the token is still there from steps 1-2), type:
  ```
  bash scripts/svnit/setup.sbatch
  ```
  It prints a lot of text for 10-30 minutes. Wait for the line **`SETUP DONE`**, then type
  `unset HF_TOKEN` and go to step 10. If this also says `NO INTERNET ON THIS NODE`, stop and send a
  screenshot.

- **`SETUP PARTLY DONE`** with a line above it saying `meta-llama/Llama-3.1-8B-Instruct refused`:
  everything except the Llama 8B model is in place. Tell the person who sent you this guide; they have
  to accept Meta's licence for that model with their Hugging Face account. Meanwhile go on with step 10.
  When they say it's done, do steps 1-3 again (it only downloads what is missing), then `unset HF_TOKEN`.

- **`HF_TOKEN IS MISSING`**: steps 1 and 2 weren't done in this same terminal window. Do steps 1-3 again.

- **`401`, `403`, `GatedRepoError` or `restricted`**: the token is wrong or doesn't have access.
  Ask the person who sent you this for the token again, then do steps 1-3 again.

- **"Found an incompatible version of torchao"**: the machine has an old torchao that peft will not
  load next to. We do not use it: `pip uninstall -y torchao`, then run again (the Kaggle notebook does this).
- **`RWKU download incomplete`** or **`429`** / **`Rate limited`**: Hugging Face slowed down the
  download. Wait 15 minutes, then do steps 1-3 again. Files already downloaded are kept.

- **Anything else**: send a screenshot of these 30 lines.

---

## 10. Jobs 2 and 3: test, then test-extra

```
sbatch scripts/svnit/stage.sbatch test
```
Write down the job number. Check with `squeue -u $USER` until it's gone from the list, then read the log
(replace 1234):
```
tail -n 30 slurm_gcmp_1234.log
```
- **`TEST PASSED, you can start the dev stage`**: the small model works (ignore the words "dev stage").
  Now the same for the new pieces:
  ```
  sbatch scripts/svnit/stage.sbatch test-extra
  ```
  Wait for it the same way and read its log the same way. **`TEST PASSED, you can start the extra
  stages`**: go to step 11. If one line says `FAILED` and it is the `llama8b` one while setup said
  `SETUP PARTLY DONE`, that's expected; go to step 11 anyway.
- **`TEST FAILED`**: don't continue. Send a screenshot of these lines. The message also names a
  file ending in `.log` (inside the `logs` folder). Show its end by typing `tail -n 40 ` (with a space
  at the end), pasting that file name after it, and pressing Enter. Send a screenshot of that too.

---

## 11. Job 4: extra (the second round)

```
sbatch scripts/svnit/stage.sbatch extra
```
Write down the job number. **You can now disconnect and close everything.** The job keeps running
on Aurora by itself.

**Checking on it later** (log in as in steps 5-6, then `cd ~/gcmp`):
```
squeue -u $USER
```
```
tail -n 20 slurm_gcmp_1234.log
```
Each part starts with a line like `=== elude ===`. After each run finishes, the log gets one line like:
```
[3/100] E03_Barack_Obama gcmp (elude): done in 4 min  (total 0.2 h)
```
- `[3/100]` means the 3rd of 100 runs of this part.
- `done in 4 min` means that run worked.
- `total 0.2 h` is the time since this part started.

Between lines, nothing new appears for 5-30 minutes (longer for the 7B and 8B models). That is normal.

**It's finished when** the job has left `squeue` and the log ends with:
```
ALL STAGES ASKED FOR ARE DONE.
job finished ...
```
If instead it ends with `NOT FINISHED: ...` (the job hit Aurora's time limit, or some runs failed),
submit **the same command again**. Runs that already finished are skipped (they say `already done`), so
no work is lost. If the same run fails twice, send a screenshot. To see how far it is at any time:
```
python scripts/run_all.py status
```
The lines under "second round" count the finished runs of each part.

**One part only** (if the person who sent you this asks for it): replace `extra` with the part's name,
for example `sbatch scripts/svnit/stage.sbatch qwen7b`.

**To cancel a job** you started by mistake (replace 1234):
```
scancel 1234
```

> Don't run the `dev` or `full` stages: Kaggle runs them, and two places working on the same stage
> make a mess of the results.

## 12. Only one job at a time

The GPUs are shared by the whole department. Start the next job only after the previous one has left
`squeue`, and never submit the same job twice at the same time.

---

## 13. Copy the results back and send them

You need the files `results_extra.zip` and `logs_extra.zip` from Aurora's `gcmp` folder. They are
remade at the end of every `extra` job, so they always hold everything finished so far; sending them
after each job (not only at the very end) is welcome.

- **Windows (MobaXterm):** in the left panel, double-click the `gcmp` folder. Right-click
  `results_extra.zip` → **Download**, and save it to her Downloads folder. Do the same for `logs_extra.zip`.
- **Windows without MobaXterm:** open a **second** PowerShell window (not logged in to Aurora) and type
  these two commands (replace `USERNAME`, then the invisible password each time):
  ```
  scp USERNAME@172.21.0.10:~/gcmp/results_extra.zip $HOME\Downloads\
  ```
  ```
  scp USERNAME@172.21.0.10:~/gcmp/logs_extra.zip $HOME\Downloads\
  ```
- **Linux:** open a **second** terminal (not logged in to Aurora) and type these two commands
  (replace `USERNAME`, then the invisible password each time):
  ```
  scp USERNAME@172.21.0.10:~/gcmp/results_extra.zip ~/Downloads/
  ```
  ```
  scp USERNAME@172.21.0.10:~/gcmp/logs_extra.zip ~/Downloads/
  ```

Then send the two files from her computer to the person who sent you this guide (Google Drive,
WhatsApp Web or email in her browser, or the remote app's file transfer). Afterwards, ask the PhD
student whether to delete the two copies from her Downloads folder.

When you're done, log out of Aurora:
```
exit
```

---

## 14. Problems and what to do

| What you see | What to do |
|---|---|
| `ssh: connect to host 172.21.0.10 ... timed out` or `No route to host` | Her computer isn't on the SVNIT network, or Aurora is down. Tell the PhD student. |
| `Permission denied, please try again.` when logging in | Wrong password (remember it's invisible while typing). Try again carefully; after 2 failures, ask the PhD student. |
| `module: command not found` | You aren't logged in to Aurora. That window is her own computer. Do step 6 again. |
| `python: command not found` | Do `module load anaconda3-2024.2` first (step 8, part 3). |
| `cd: gcmp: No such file or directory` | You aren't in the home folder, or the unzip didn't happen. Do step 8 again from part 1. |
| `sbatch: error: ...` | Make sure you're inside the folder: `cd ~/gcmp`, then try again. If it repeats, send a screenshot. |
| The job stays `PD` for a long time | It's waiting for a free GPU. That's normal; just wait. If it's still `PD` after a day, tell the PhD student. |
| The log says `CUDA out of memory` | Someone else's job is using the same GPU. Submit the same command again later. If it keeps happening only in the `qwen7b` or `llama8b` part, send a screenshot. |
| The log says `Disk quota exceeded` or `No space left on device` | The account's 100 GB is full. Tell the PhD student; don't delete anything yourself. |
| The log says `No NVIDIA GPU found` | Send a screenshot of the log. |
| Anything else | Take a screenshot of the whole terminal and send it to the person who sent you this. Don't try random fixes. |

---

## 15. All commands in order (once you've done it once)

```
ssh USERNAME@172.21.0.10
cd ~/gcmp
squeue -u $USER
sbatch scripts/svnit/stage.sbatch test
sbatch scripts/svnit/stage.sbatch test-extra
sbatch scripts/svnit/stage.sbatch extra
python scripts/run_all.py status
tail -n 20 slurm_gcmp_JOBNUMBER.log
exit
```
