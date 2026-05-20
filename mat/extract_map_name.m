function map_name = extract_map_name(img)
    % EXTRACT_MAP_NAME - DCT Mid-Frequency Steganography (Extractor)
    %
    % Extracts the map name string from mid-frequency DCT coefficients of 8x8
    % blocks in the Blue channel. Must be used with embed_map_name.m.
    %
    % Method:
    %   1. Walk 8x8 blocks in the Blue channel
    %   2. Apply 2D DCT to each block
    %   3. Read the parity of the mid-frequency coefficient (position 4,3)
    %      as a bit (even=0, odd=1)
    %   4. Accumulate bits into bytes; stop at null terminator (byte 0x00)
    %
    % Args:
    %   img - RGB stego image (uint8) — must be the same image written by
    %         embed_map_name (PNG format; lossless compression preserves DCT)
    %
    % Returns:
    %   map_name - Extracted string (e.g., 'Lorenz')

    [M, N, ~] = size(img);

    % --- DCT Mid-Frequency Target (must match embed_map_name) ---
    COEFF_ROW = 4;
    COEFF_COL = 3;

    % --- Block Grid ---
    num_blocks_row = floor(M / 8);
    num_blocks_col = floor(N / 8);

    B = double(img(:,:,3));    % Blue channel

    % --- Bit Extraction Loop ---
    current_byte_bits = zeros(1, 8);
    bit_count         = 0;
    extracted_chars   = [];

    for br = 1:num_blocks_row
        for bc = 1:num_blocks_col

            % Extract 8x8 block
            r1 = (br-1)*8 + 1;  r2 = r1 + 7;
            c1 = (bc-1)*8 + 1;  c2 = c1 + 7;
            block = B(r1:r2, c1:c2);

            % Forward DCT
            D = dct2(block);

            % Read parity of mid-frequency coefficient
            coeff_val = D(COEFF_ROW, COEFF_COL);
            bit = mod(round(coeff_val), 2);

            % Handle negative parity: mod in MATLAB can return negative
            % values for negative numbers, so force to 0 or 1
            if bit < 0
                bit = bit + 2;
            end
            bit = double(logical(bit));   % Ensure 0 or 1

            % Accumulate into byte (MSB first)
            bit_count = bit_count + 1;
            current_byte_bits(bit_count) = bit;

            if bit_count == 8
                byte_val = bi2de(current_byte_bits, 'left-msb');

                % Null terminator = end of string
                if byte_val == 0
                    map_name = extracted_chars;
                    fprintf('extract_map_name: Extracted "%s" from DCT coefficients.\n', map_name);
                    return;
                end

                extracted_chars = [extracted_chars, char(byte_val)]; %#ok<AGROW>
                bit_count = 0;
                current_byte_bits = zeros(1, 8);
            end
        end
    end

    % If we never hit a null terminator, return whatever we accumulated
    % (should not happen with valid stego images)
    map_name = extracted_chars;
    if isempty(map_name)
        fprintf('extract_map_name: Warning — no map name found in DCT coefficients.\n');
    else
        fprintf('extract_map_name: Warning — null terminator not found. Returning: "%s"\n', map_name);
    end
end
