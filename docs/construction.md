# Construction overview

GIFTBench is assembled from ADE20K-derived pristine sources through several manipulation families: splicing, copy–move, removal, AI editing, fusion, and multi-source composition. Each retained sample is paired with a final manipulation mask and a structured record describing its split and taxonomy.

The construction workflow includes generation, mask creation, quality filtering, duplicate/content checks, visual review, and release-time mask normalization. The release package contains only the final fake image and mask for each retained sample; raw masks and filtered-out candidates are not part of the public media package.

The exact implementation scripts are being separated from the old submission directory. Any script moved to the public repository must accept command-line paths and must not contain private paths, credentials, or temporary experiment outputs.

