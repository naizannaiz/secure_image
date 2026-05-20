function img_out = embed_map_name(img, map_name)
    % EMBED_MAP_NAME - DCT Mid-Frequency Steganography
    %
    % Embeds the map name string into mid-frequency DCT coefficients of 8x8
    % blocks in the Blue channel. This is significantly more robust against
    % statistical steganalysis (chi-square, RS analysis) than LSB embedding.
    %
    % Method:
    %   1. Convert map_name to bits (with null terminator)
    %   2. Walk 8x8 blocks in the Blue channel
    %   3. Apply 2D DCT to each block
    %   4. Embed 1 bit per block into a mid-frequency coefficient (position 4,3)
    %      by quantizing it to be even (0) or odd (1)
    %   5. Apply inverse DCT and reconstruct the image
    %
    % Args:
    %   img      - RGB image (uint8), must be large enough for the payload
    %   map_name - String to embed (e.g., 'Lorenz')
    %
    % Returns:
    %   img_out  - Stego image with map name embedded (uint8 RGB)

    img_out = img;
    [M, N, ~] = size(img_out);

    % --- Payload Preparation ---
    % Append null terminator so extractor knows where the string ends
    name_bytes = [uint8(map_name), 0];         % e.g., 'Lorenz\0'
    name_bits  = de2bi(name_bytes, 8, 'left-msb')';
    name_bits  = name_bits(:);                 % Column vector of bits
    num_bits   = length(name_bits);

    % --- Capacity Check ---
    % Each 8x8 block in the Blue channel holds 1 bit
    num_blocks_row = floor(M / 8);
    num_blocks_col = floor(N / 8);
    total_blocks   = num_blocks_row * num_blocks_col;

    if num_bits > total_blocks
        error(['embed_map_name: Image too small for DCT embedding. ' ...
               'Need %d blocks, have %d. Use a larger image or shorter map name.'], ...
               num_bits, total_blocks);
    end

    % --- DCT Embedding into Blue Channel ---
    % Mid-frequency target coefficient within 8x8 block (1-indexed).
    % Position (4,3) is a robust mid-frequency choice — far from DC (1,1)
    % and from the noisy high-freq corners.
    COEFF_ROW = 4;
    COEFF_COL = 3;

    B = double(img_out(:,:,3));   % Work on Blue channel as double

    bit_idx = 1;
    for br = 1:num_blocks_row
        for bc = 1:num_blocks_col
            if bit_idx > num_bits
                break;
            end

            % Extract 8x8 block
            r1 = (br-1)*8 + 1;  r2 = r1 + 7;
            c1 = (bc-1)*8 + 1;  c2 = c1 + 7;
            block = B(r1:r2, c1:c2);

            % Forward DCT
            D = dct2(block);

            % Embed bit by forcing the target coefficient to be even or odd
            % Quantize: round to nearest even or odd integer
            coeff = D(COEFF_ROW, COEFF_COL);
            coeff_rounded = round(coeff);

            target_bit = name_bits(bit_idx);

            % Adjust parity: if current parity != target bit, add 1
            if mod(coeff_rounded, 2) ~= target_bit
                coeff_rounded = coeff_rounded + 1;
            end

            D(COEFF_ROW, COEFF_COL) = coeff_rounded;

            % Inverse DCT and write back
            B(r1:r2, c1:c2) = idct2(D);

            bit_idx = bit_idx + 1;
        end
        if bit_idx > num_bits
            break;
        end
    end

    % Clamp to valid uint8 range and write back Blue channel
    img_out(:,:,3) = uint8(max(0, min(255, round(B))));

    fprintf('embed_map_name: Embedded %d chars (%d bits) into DCT coefficients.\n', ...
            length(map_name), num_bits);
end
