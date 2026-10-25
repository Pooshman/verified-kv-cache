# DSMLP access request

Purush's individual application was submitted on October 24, 2026. The live form displayed: “Thank you. ITS/Educational Technology Services, and/or ITS/Research IT Services, will respond to you soon.” This confirms submission, not an allocation. The form states a response target of three business days; no follow-up automation was created.

## Each person applies

Use the official [DSMLP request form](https://docs.google.com/forms/d/e/1FAIpQLSdEZvIfDhSJWz9-uxCCrhuCWOdCKPQwLksy-RdHfOQb3LQEkw/viewform). Its current instructions require an individual request from each teammate who needs access. That is more specific than the [overview page](https://blink.ucsd.edu/faculty/instruction/tech-guide/dsmlp/), which describes one team member submitting. Abdulaziz must use his own university identity and answer his personal enrollment questions himself.

The application identifies CSE 291Y, Building Secure Systems with Rust, Fall 2026, and Prof. Deian Stefan as the course instructor. It explicitly says this is a regularly scheduled course project, not independent-study enrollment or separately confirmed research sponsorship, and asks staff whether an instructor-managed course allocation is required.

## Request submitted

The project is a vAttention-style KV-cache manager in Rust. We will investigate ownership, contiguous mappings, byte bounds, clearing before page reuse, and GPU completion with Flux and real CUDA VMM experiments. Evaluation uses synthetic request-and-offset patterns and small public-model inference workloads.

Requested software: ordinary Linux NVIDIA CUDA driver VMM access, unprivileged CUDA development tools, ideally Compute Sanitizer, Rust 1.98.0, pinned Flux/nightly, Z3, and liquid-fixpoint in our own workspace. We can adapt to an existing supported container. No custom driver, privileged container, production service, or large model training was requested. The stated data plan excludes P3/P4 sensitive data.

| Estimate | Submitted value |
|---|---|
| GPU use | 10 GPU-hours per week, 70 total |
| CPU use | 200 CPU-hours total |
| Storage | 30 GB |
| Simultaneous GPU need | One GPU; 8 GB adequate for initial synthetic tests, 16 GB helpful for small inference workloads |
| Initial access end | December 12, 2026 |

These are initial planning estimates, not measured consumption or a guaranteed allocation. December 12 is based on the end of [Fall finals](https://blink.ucsd.edu/instructors/resources/academic/calendars/2026.html), not a confirmed CSE 291Y project deadline. Exact course deliverables and deadline remain a separate staff-source task. The optional external-funding field was left blank rather than inventing funding information.

Access confirmation, any staff routing requirement, and the first successful campus GPU probe belong in the [DSMLP access issue](https://github.com/Pooshman/verified-kv-cache/issues/9). Once access exists, record the actual container, driver, GPU, VMM capability, queried granularity, and host/Flux check results. Run small correctness experiments before planning benchmarks around campus availability.
